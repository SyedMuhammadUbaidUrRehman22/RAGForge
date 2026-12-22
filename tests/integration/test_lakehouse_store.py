"""The commit protocol: a snapshot counts only when PostgreSQL names it."""

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError, OperationalError

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

import pyarrow as pa
from conftest import record_run
from lakehouse_support import build_document, export_all

from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.lakehouse import extract
from ragforge.lakehouse.errors import LakehouseUnavailableError
from ragforge.lakehouse.ledger import pending_counts, pending_entities, record_exports
from ragforge.lakehouse.store import NAMESPACE, Lakehouse
from ragforge.lakehouse.tables import TABLES
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.processing.stage import is_transient
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.storage.objects import read_verified

pytestmark = pytest.mark.integration

GUIDE = "# Guide\n\n" + "\n\n".join(
    f"Paragraph {number} explains snapshot isolation in some detail." for number in range(60)
)


@pytest.fixture
def chunked(
    tmp_path: Path,
    normalization: NormalizationService,
    chunking: ChunkingService,
    lexical: LexicalIndexService,
    ingestion: Any,
) -> Any:
    """One ingested, normalized, chunked, and lexically indexed document."""

    file = tmp_path / "guide.md"
    file.write_text(GUIDE, encoding="utf-8")
    document = ingestion.ingest_file(file).document_id
    normalized = normalization.normalize(document).normalization_id
    result = chunking.chunk(normalized)
    lexical.index(result.chunk_set_id)
    return result


def write_chunks(lakehouse: Lakehouse, **commit: Any) -> Any:
    """Export the chunk sets that PostgreSQL has and the lakehouse does not."""

    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        with extract.snapshot(lakehouse.engine) as (connection, moment):
            sets = pending_entities(connection, "chunks", 100)
            session.append("chunks", extract.chunks(connection, sets))
            rows = extract.documents(connection)
        definition = lakehouse.definitions["documents"]
        session.replace_all("documents", rows, extract.content_digest(definition, rows))
        return session.commit(
            complete=True,
            source_time=moment,
            record=lambda connection, number: record_exports(connection, "chunks", sets, number),
            **commit,
        )


def current_snapshot(lakehouse: Lakehouse, name: str) -> int:
    snapshot = lakehouse.table(name).current_snapshot()
    assert snapshot is not None
    return snapshot.snapshot_id


def test_the_first_commit_creates_every_table_at_its_current_version(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    assert lakehouse.head() is None
    commit = write_chunks(lakehouse)
    assert lakehouse.head() == commit
    assert set(commit.tables) == {table.name for table in TABLES}
    for definition in TABLES:
        table = lakehouse.table(definition.name)
        assert commit.tables[definition.name].schema_version == definition.version
        assert [f.name for f in table.schema().fields] == [
            c.name for c in definition.current_columns()
        ]
        assert not lakehouse.read(commit, definition.name).num_rows or definition.name in (
            "chunks",
            "documents",
        )
        # Not shared with a table of the same name that another database has in this bucket.
        prefix = f"s3://{lakehouse.settings.lakehouse_bucket}/{NAMESPACE}/{definition.name}-"
        assert len(table.location().removeprefix(prefix)) == 32
    rows = lakehouse.read(commit, "chunks").sort_by("chunk_index").to_pylist()
    assert [row["chunk_index"] for row in rows] == list(range(chunked.chunk_count))
    assert {row["commit_id"] for row in rows} == {commit.commit_id}
    assert {row["record_version"] for row in rows} == {1}
    assert commit.tables["chunks"].added_rows == commit.tables["chunks"].row_count == len(rows)
    with lakehouse.engine.connect() as connection:
        assert pending_counts(connection)["chunks"] == 0


def test_writes_without_a_commit_row_are_undone_and_exported_once(
    lakehouse: Lakehouse, chunked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The crash window: Iceberg has the rows, PostgreSQL has no commit."""

    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        first = session.commit(complete=False)
    # Without the immediate clean-up, this is what a killed process leaves behind.
    monkeypatch.setattr("ragforge.lakehouse.store.WriteSession.abandon", lambda self: None)
    with pytest.raises(RuntimeError), lakehouse.write("sync", run) as session:
        with extract.snapshot(lakehouse.engine) as (connection, _):
            sets = pending_entities(connection, "chunks", 100)
            session.append("chunks", extract.chunks(connection, sets))
        raise RuntimeError("killed")
    monkeypatch.undo()
    assert current_snapshot(lakehouse, "chunks") != first.tables["chunks"].snapshot_id
    assert lakehouse.read(first, "chunks").num_rows == 0  # readers go by the commit

    commit = write_chunks(lakehouse)
    assert commit.commit_id > first.commit_id
    assert lakehouse.read(commit, "chunks").num_rows == chunked.chunk_count
    assert lakehouse.table("chunks").scan().to_arrow().num_rows == chunked.chunk_count


def test_a_first_write_that_never_committed_does_not_block_the_next(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    """The same crash before any commit exists, and before the schema last evolved."""

    before = Lakehouse(
        lakehouse.engine,
        lakehouse.objects,
        lakehouse.settings,
        [definition.at_version(1) for definition in TABLES],
    )
    run = record_run(lakehouse.engine)
    with pytest.raises(RuntimeError), before.write("sync", run) as session:
        with extract.snapshot(lakehouse.engine) as (connection, _):
            rows = extract.chunks(connection, [chunked.chunk_set_id])
        session.append("chunks", rows)
        raise RuntimeError("killed")
    assert lakehouse.head() is None
    assert lakehouse.table("chunks").scan().to_arrow().num_rows == chunked.chunk_count

    commit = write_chunks(lakehouse)
    assert lakehouse.read(commit, "chunks").num_rows == chunked.chunk_count
    for definition in TABLES:
        found = lakehouse.read(commit, definition.name).column_names
        assert found == [column.name for column in definition.current_columns()]


def test_an_error_inside_the_session_sets_the_tables_back_at_once(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    commit = write_chunks(lakehouse)
    run = record_run(lakehouse.engine)
    with pytest.raises(RuntimeError), lakehouse.write("sync", run) as session:
        with extract.snapshot(lakehouse.engine) as (connection, _):
            rows = extract.chunks(connection, [chunked.chunk_set_id])
        session.append("chunks", rows)
        raise RuntimeError("boom")
    assert current_snapshot(lakehouse, "chunks") == commit.tables["chunks"].snapshot_id
    assert lakehouse.head() == commit


def test_a_failed_commit_transaction_leaves_neither_a_commit_nor_ledger_rows(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    run = record_run(lakehouse.engine)

    def record(connection: Any, number: int) -> None:
        record_exports(connection, "chunks", [chunked.chunk_set_id], number)
        raise RuntimeError("ledger failed")

    with pytest.raises(RuntimeError), lakehouse.write("sync", run) as session:
        session.commit(complete=True, record=record)
    assert lakehouse.head() is None
    with lakehouse.engine.connect() as connection:
        assert pending_counts(connection)["chunks"] == 1


def test_only_one_writer_at_a_time(lakehouse: Lakehouse) -> None:
    run = record_run(lakehouse.engine)
    errors: list[BaseException] = []

    def second() -> None:
        try:
            with lakehouse.write("sync", run):
                pass
        except BaseException as error:
            errors.append(error)

    with lakehouse.write("sync", run) as session:
        waiting = threading.Thread(target=second)
        waiting.start()
        waiting.join(timeout=20)
        assert not waiting.is_alive()
        session.commit(complete=True)
    [error] = errors
    assert isinstance(error, OperationalError) and is_transient(error)
    with lakehouse.write("sync", run):  # the lock was released
        pass


def test_a_writer_that_lost_its_lock_cannot_commit(lakehouse: Lakehouse, chunked: Any) -> None:
    run = record_run(lakehouse.engine)
    with pytest.raises(DBAPIError), lakehouse.write("sync", run) as session:
        with lakehouse.engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' "
                    "AND pid <> pg_backend_pid() AND database = "
                    "(SELECT oid FROM pg_database WHERE datname = current_database()) "
                    "AND (classid::bigint << 32 | objid::bigint) = "
                    "hashtextextended('ragforge.lakehouse:' || current_schema(), 0)"
                )
            )
        session.commit(complete=True)
    assert lakehouse.head() is None
    write_chunks(lakehouse)


def test_a_writer_overtaken_in_iceberg_fails_instead_of_retrying(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    write_chunks(lakehouse)
    run = record_run(lakehouse.engine)
    with (
        pytest.raises(LakehouseUnavailableError) as raised,
        lakehouse.write("sync", run) as session,
    ):
        other = lakehouse.table("chunks")
        other.append(other.schema().as_arrow().empty_table())
        with extract.snapshot(lakehouse.engine) as (connection, _):
            session.append("chunks", extract.chunks(connection, [chunked.chunk_set_id]))
    assert is_transient(raised.value)


def test_state_tables_are_rewritten_only_when_they_change(
    lakehouse: Lakehouse, chunked: Any, ingestion: Any
) -> None:
    first = write_chunks(lakehouse)
    second = write_chunks(lakehouse)
    assert first.tables["documents"].snapshot_id == second.tables["documents"].snapshot_id
    assert second.tables["documents"].added_rows == 0
    ingestion.delete_document(chunked.document_id)
    third = write_chunks(lakehouse)
    assert third.tables["documents"].snapshot_id != second.tables["documents"].snapshot_id
    # Time travel: each commit still shows the state of its time.
    states = [
        lakehouse.read(commit, "documents").column("lifecycle_state").to_pylist()
        for commit in (first, third)
    ]
    assert states == [["active"], ["deleted"]]


def test_commits_are_found_by_id_and_by_time(lakehouse: Lakehouse, chunked: Any) -> None:
    first = write_chunks(lakehouse)
    second = write_chunks(lakehouse)
    assert lakehouse.commit(first.commit_id) == first
    assert lakehouse.commits() == [second, first]
    assert lakehouse.commit_as_of(first.source_time) == first
    with pytest.raises(NotFoundError):
        lakehouse.commit(second.commit_id + 1000)
    with lakehouse.engine.begin() as connection:
        connection.execute(
            text("UPDATE lakehouse_commits SET expired_at = now() WHERE commit_id = :id"),
            {"id": first.commit_id},
        )
    with pytest.raises(NotFoundError):
        lakehouse.commit_as_of(first.source_time)
    with pytest.raises(ConflictError, match="expired"):
        lakehouse.read(lakehouse.commit(first.commit_id), "chunks")


def test_a_replaced_or_missing_table_is_reported_not_reused(
    lakehouse: Lakehouse, chunked: Any
) -> None:
    write_chunks(lakehouse)
    run = record_run(lakehouse.engine)
    lakehouse.catalog.drop_table((NAMESPACE, "chunks"))
    with (
        pytest.raises(ArtifactIntegrityError, match="chunks is missing"),
        lakehouse.write("sync", run),
    ):
        pass


def test_storage_errors_while_duckdb_streams_a_table_stay_domain_errors(
    lakehouse: Lakehouse, chunked: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    duckdb = pytest.importorskip("duckdb")
    commit = write_chunks(lakehouse)
    with duckdb.connect() as duck:
        assert lakehouse.load(duck, commit, "chunks", "found") == chunked.chunk_count

        def failing(self: Any) -> pa.RecordBatchReader:
            def batches() -> Iterator[pa.RecordBatch]:
                raise OSError("connection refused")
                yield

            return pa.RecordBatchReader.from_batches(pa.schema([("a", pa.int64())]), batches())

        with monkeypatch.context() as patch:
            patch.setattr("pyiceberg.table.DataScan.to_arrow_batch_reader", failing)
            with pytest.raises(LakehouseUnavailableError) as raised:
                lakehouse.load(duck, commit, "chunks", "found")
        assert is_transient(raised.value)

        [task] = lakehouse.scan(commit, "chunks").plan_files()
        bucket, _, key = task.file.file_path.removeprefix("s3://").partition("/")
        lakehouse.objects.remove_object(bucket, key)
        with pytest.raises(ArtifactIntegrityError, match="chunks is missing"):
            lakehouse.load(duck, commit, "chunks", "found")


def test_partitions_select_exactly_their_rows(lakehouse: Lakehouse, chunked: Any) -> None:
    with lakehouse.engine.begin() as connection:
        connection.execute(text("UPDATE chunk_sets SET created_at = '2026-01-31T23:59:59.5Z'"))
    write_chunks(lakehouse)
    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        with lakehouse.engine.begin() as connection:
            connection.execute(text("UPDATE chunk_sets SET created_at = '2026-02-01T00:00:00Z'"))
        with extract.snapshot(lakehouse.engine) as (connection, _):
            session.append("chunks", extract.chunks(connection, [chunked.chunk_set_id]))
        commit = session.commit()
    parts = lakehouse.partitions(commit, "chunks")
    assert [part.label for part in parts] == ["2026-01", "2026-02"]
    for part in parts:
        assert part.files == part.small_files == 1
        assert lakehouse.read(commit, "chunks", part.where).num_rows == part.rows
        assert part.rows == chunked.chunk_count
    [whole] = lakehouse.partitions(commit, "documents")
    assert whole.label == "all"


def test_the_export_snapshot_is_read_only_and_repeatable(
    lakehouse: Lakehouse, chunked: Any, ingestion: Any, tmp_path: Path
) -> None:
    with extract.snapshot(lakehouse.engine) as (connection, _):
        before = extract.documents(connection).num_rows
        other = tmp_path / "other.md"
        other.write_text("# Other\n\nIngested while the export reads.", encoding="utf-8")
        ingestion.ingest_file(other)
        assert extract.documents(connection).num_rows == before == 1
        with pytest.raises(DBAPIError, match="read-only"):
            connection.execute(text("DELETE FROM documents"))


def test_extracted_rows_match_the_table_definitions(
    lakehouse: Lakehouse, chunked: Any, embedding: Any
) -> None:
    embedded = embedding.embed(chunked.chunk_set_id)

    def read(uri: str, sha256: str, size: int) -> bytes:
        return read_verified(lakehouse.objects, uri, sha256, size)

    with extract.snapshot(lakehouse.engine) as (connection, _):
        runs = pending_entities(connection, "pipeline_facts", 100)
        found = {
            "documents": extract.documents(connection),
            "corpus_sets": extract.corpus_sets(connection),
            "normalized_documents": extract.normalized_documents(
                connection, pending_entities(connection, "normalized_documents", 10), read
            ),
            "chunks": extract.chunks(connection, [chunked.chunk_set_id]),
            "embeddings": extract.embeddings(connection, [embedded.embedding_set_id]),
            "pipeline_facts": extract.pipeline_facts(connection, runs),
        }
    for name, rows in found.items():
        assert rows.schema == lakehouse.definitions[name].arrow_schema()
        assert rows.num_rows, name
    [corpus] = found["corpus_sets"].to_pylist()
    assert corpus["lexical_analyzers"] and len(corpus["embedding_model_ids"]) == 1
    [document] = found["normalized_documents"].to_pylist()
    chunk = found["chunks"].sort_by("chunk_index").to_pylist()[-1]
    assert document["text"][chunk["start_offset"] : chunk["end_offset"]] == chunk["text"]
    assert document["word_count"] == len(document["text"].split())
    facts = found["pipeline_facts"].to_pylist()
    assert sorted(row["stage"] for row in facts) == [
        "chunking",
        "embedding",
        "ingestion",
        "lexical_indexing",
        "normalization",
    ]
    assert {(row["attempt_number"], row["attempt_count"]) for row in facts} == {(1, 1)}


def test_the_catalog_uses_the_control_plane(lakehouse: Lakehouse, database: Engine) -> None:
    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        session.commit(complete=True)
    with database.connect() as connection:
        names = connection.scalars(text("SELECT table_name FROM iceberg_tables ORDER BY 1")).all()
    assert names == sorted(table.name for table in TABLES)


def test_the_shared_test_export_fills_every_table_once(
    lakehouse: Lakehouse, ingestion: Any, tmp_path: Path
) -> None:
    build_document(ingestion, tmp_path / "a.md", GUIDE)
    build_document(ingestion, tmp_path / "b.md", "# B\n\nA second, short document.")
    first = export_all(lakehouse)
    assert first.tables["documents"].row_count == 2
    assert first.tables["corpus_sets"].row_count == 2
    assert first.tables["normalized_documents"].row_count == 2
    assert first.tables["pipeline_facts"].row_count == 8
    second = export_all(lakehouse)
    for name in first.tables:
        assert second.tables[name].snapshot_id == first.tables[name].snapshot_id, name
