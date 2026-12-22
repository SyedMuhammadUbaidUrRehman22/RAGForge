"""The sync: PostgreSQL and the Silver artifacts arrive in the lakehouse exactly once."""

import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow as pa
import pytest
from sqlalchemy import Engine, text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from conftest import record_run
from lakehouse_support import build_document, export_rows

from ragforge.domain.errors import ArtifactIntegrityError, ConflictError
from ragforge.embeddings.service import EmbeddingService
from ragforge.evaluation.retrieval import RetrievalEvaluator, load_dataset
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse import extract
from ragforge.lakehouse.errors import LakehouseUnavailableError
from ragforge.lakehouse.ledger import SOURCES
from ragforge.lakehouse.store import Lakehouse, WriteSession
from ragforge.lakehouse.sync import LakehouseSync, SyncReport
from ragforge.lakehouse.tables import COMMIT_COLUMN, TABLE_NAMES, TABLES, VERSION_COLUMN
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.garbage import GarbageCollector
from ragforge.storage.objects import split_uri
from ragforge.storage.runs import finish_run

pytestmark = pytest.mark.integration

WORKER = Path(__file__).with_name("lakehouse_sync_worker.py")
DEADLINE_SECONDS = 60
HISTORY = tuple(source.table for source in SOURCES)
NOTES = {
    "alpha.md": "# Alpha\n\nAlpha explains how lighthouses guide ships at night.\n",
    "beta.md": "# Beta\n\nBeta explains how harbours shelter ships from storms.\n",
    "gamma.md": "# Gamma\n\nGamma explains how tides move sand along a coast.\n",
}


@pytest.fixture
def corpus(tmp_path: Path, ingestion: IngestionService) -> dict[str, tuple[UUID, UUID]]:
    """Three chunked and lexically indexed documents: name to (document, chunk set)."""

    return {name: build_document(ingestion, tmp_path / name, body) for name, body in NOTES.items()}


def batches_of(lakehouse: Lakehouse, entities: int) -> None:
    lakehouse.settings = lakehouse.settings.model_copy(
        update={"lakehouse_batch_entities": entities}
    )


def query(engine: Engine, sql: str, **parameters: Any) -> list[tuple[Any, ...]]:
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(text(sql), parameters)]


def ordered(name: str, rows: pa.Table) -> list[dict[str, Any]]:
    """Rows without the writer's stamps, in key order."""

    [definition] = [table for table in TABLES if table.name == name]
    stamps = (COMMIT_COLUMN, VERSION_COLUMN)
    plain = [{k: v for k, v in row.items() if k not in stamps} for row in rows.to_pylist()]
    return sorted(plain, key=lambda row: tuple(row[column] for column in definition.key))


def in_lakehouse(lakehouse: Lakehouse) -> dict[str, list[dict[str, Any]]]:
    """Every table at the head commit."""

    head = lakehouse.head()
    assert head is not None
    return {name: ordered(name, lakehouse.read(head, name)) for name in TABLE_NAMES}


def in_postgres(lakehouse: Lakehouse) -> dict[str, list[dict[str, Any]]]:
    """What every table would hold if PostgreSQL were exported whole now."""

    with extract.snapshot(lakehouse.engine) as (connection, _):
        found = {
            "documents": extract.documents(connection),
            "corpus_sets": extract.corpus_sets(connection),
        }
        for source in SOURCES:
            ids = connection.scalars(
                text(f"SELECT s.{source.key} FROM {source.relation} s WHERE {source.where}")
            )
            found[source.table] = export_rows(lakehouse, connection, source.table, list(ids))
    return {name: ordered(name, rows) for name, rows in found.items()}


def assert_mirrors(lakehouse: Lakehouse) -> dict[str, list[dict[str, Any]]]:
    """Each row of PostgreSQL is in the lakehouse exactly once, and nothing else is."""

    stored, expected = in_lakehouse(lakehouse), in_postgres(lakehouse)
    for name in TABLE_NAMES:
        assert stored[name] == expected[name], name  # equal lists: no loss and no duplicate
    return stored


def other_control_tables(engine: Engine) -> dict[str, tuple[Any, ...]]:
    """Row count and digest of every table that a sync must not change."""

    written = ("pipeline_runs", "stage_attempts")
    names = [
        name
        for (name,) in query(
            engine, "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
        )
        if name not in written and not name.startswith(("lakehouse_", "iceberg_"))
    ]
    digest = "md5(COALESCE(string_agg(t::text, '|' ORDER BY t::text), ''))"
    return {name: query(engine, f'SELECT count(*), {digest} FROM "{name}" t')[0] for name in names}


def objects_of(lakehouse: Lakehouse) -> list[tuple[str, str]]:
    listed = lakehouse.objects.list_objects(lakehouse.settings.lakehouse_bucket, recursive=True)
    return sorted((item.object_name or "", item.etag or "") for item in listed)


def snapshots_of(lakehouse: Lakehouse) -> dict[str, list[int]]:
    return {
        name: [s.snapshot_id for s in lakehouse.table(name).metadata.snapshots]
        for name in TABLE_NAMES
    }


def byte_count(engine: Engine, report: SyncReport) -> int:
    [(count,)] = query(
        engine, "SELECT byte_count FROM stage_attempts WHERE run_id = :run", run=report.run_id
    )
    return int(count)


def test_a_sync_exports_everything_once_in_batches_and_the_next_one_writes_nothing(
    tmp_path: Path,
    lakehouse: Lakehouse,
    corpus: dict[str, tuple[UUID, UUID]],
    embedding: EmbeddingService,
    retrieval: RetrievalService,
) -> None:
    engine = lakehouse.engine
    for _, chunk_set in list(corpus.values())[:2]:
        embedding.embed(chunk_set)
    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        '{"id": "a", "question": "lighthouses", "documents": ["alpha.md"]}\n'
        '{"id": "b", "question": "harbours", "documents": ["beta.md"]}\n',
        encoding="utf-8",
    )
    RetrievalEvaluator(retrieval).evaluate(
        load_dataset(dataset, tmp_path), [RetrievalRequest(query="-", method="bm25")], k=3
    )
    # A finished run of another lakehouse stage is not a fact to export either.
    validation = record_run(engine, "lakehouse_validation")
    with engine.begin() as connection:
        finish_run(connection, validation, "succeeded")
    batches_of(lakehouse, 2)
    untouched = other_control_tables(engine)

    report = LakehouseSync(lakehouse).sync()

    assert other_control_tables(engine) == untouched
    assert report.outcome == "created" and report.complete
    commits = [lakehouse.commit(number) for number in report.commits]
    assert len(commits) > 3 and commits[-1] == lakehouse.head()
    assert [c.complete for c in commits] == [False] * (len(commits) - 1) + [True]
    assert {(c.run_id, c.operation) for c in commits} == {(report.run_id, "sync")}
    stored = assert_mirrors(lakehouse)
    assert all(stored[name] for name in TABLE_NAMES)
    records = {
        source.table: query(
            engine, f"SELECT count(*) FROM {source.relation} s WHERE {source.where}"
        )[0][0]
        for source in SOURCES
    }
    assert report.exported == records and records["normalized_documents"] == 3
    assert {name: report.rows[name] for name in HISTORY} == {
        name: len(stored[name]) for name in HISTORY
    }
    assert not [f for f in stored["pipeline_facts"] if f["stage"].startswith("lakehouse")]
    assert byte_count(engine, report) > 0

    snapshots, objects = snapshots_of(lakehouse), objects_of(lakehouse)
    again = LakehouseSync(lakehouse).sync()
    assert (again.outcome, again.commits, again.complete) == ("unchanged", [], True)
    assert again.exported == dict.fromkeys(HISTORY, 0)
    assert again.rows == dict.fromkeys(TABLE_NAMES, 0)
    assert lakehouse.head() == commits[-1]
    assert snapshots_of(lakehouse) == snapshots and objects_of(lakehouse) == objects
    assert byte_count(engine, again) == 0


def test_state_tables_follow_postgresql_and_history_keeps_what_was_collected(
    tmp_path: Path,
    lakehouse: Lakehouse,
    corpus: dict[str, tuple[UUID, UUID]],
    ingestion: IngestionService,
    embedding: EmbeddingService,
) -> None:
    engine = lakehouse.engine
    (alpha, old_set), (beta, beta_set) = corpus["alpha.md"], corpus["beta.md"]
    collected = [str(embedding.embed(s).embedding_set_id) for s in (old_set, beta_set)]
    sync = LakehouseSync(lakehouse)
    first = lakehouse.commit(sync.sync().commits[-1])
    before = in_lakehouse(lakehouse)

    _, new_set = build_document(
        ingestion, tmp_path / "alpha.md", "# Alpha\n\nA second version about foghorns.\n"
    )
    # Committed late: older than every record the lakehouse already has.
    with engine.begin() as connection:
        for table in ("normalized_documents", "chunk_sets"):
            connection.execute(
                text(
                    f"UPDATE {table} SET created_at = '2020-01-01Z' WHERE normalization_id = "
                    "(SELECT normalization_id FROM chunk_sets WHERE chunk_set_id = :id)"
                ),
                {"id": new_set},
            )
    ingestion.delete_document(beta)
    collector = GarbageCollector(engine, 0)
    for inactive in collector.inactive_embedding_sets():
        assert collector.collect_embedding_set(inactive.embedding_set_id)
    for index in collector.inactive_lexical_index_sets():
        assert collector.collect_lexical_index_set(index.chunk_set_id, index.analyzer)
    for unreferenced in collector.unreferenced_vectors():
        collector.sweep_vectors(unreferenced.model_id)
    assert query(engine, "SELECT count(*) FROM embedding_sets") == [(0,)]

    report = sync.sync()

    assert report.exported["normalized_documents"] == report.exported["chunks"] == 1
    stored, expected = in_lakehouse(lakehouse), in_postgres(lakehouse)
    for name in ("documents", "corpus_sets"):
        assert stored[name] == expected[name] != before[name], name
    states = {row["document_id"]: row["lifecycle_state"] for row in stored["documents"]}
    assert states[str(beta)] == "deleted" and states[str(alpha)] == "active"
    indexes = {row["chunk_set_id"]: row for row in stored["corpus_sets"]}
    assert indexes[str(old_set)]["embedding_model_ids"] == []
    assert indexes[str(old_set)]["lexical_analyzers"] == []
    for name in HISTORY:
        assert all(row in stored[name] for row in before[name]), name
    assert {row["embedding_set_id"] for row in stored["embeddings"]} == set(collected)
    assert str(new_set) in {row["chunk_set_id"] for row in stored["chunks"]}
    # An older commit still shows the state of its time.
    assert ordered("documents", lakehouse.read(first, "documents")) == before["documents"]


def test_a_killed_sync_loses_and_duplicates_nothing(
    tmp_path: Path,
    lakehouse: Lakehouse,
    corpus: dict[str, tuple[UUID, UUID]],
    ingestion: IngestionService,
) -> None:
    engine = lakehouse.engine
    [(schema,)] = query(engine, "SELECT current_schema()")
    url = os.environ["RAGFORGE_TEST_DATABASE_URL"]
    environment = {
        **os.environ,
        "RAGFORGE_DATABASE_URL": f"{url}?options=-csearch_path%3D{schema}",
        "RAGFORGE_MINIO_ENDPOINT": ingestion.settings.minio_endpoint,
        "RAGFORGE_SILVER_BUCKET": ingestion.settings.silver_bucket,
        "RAGFORGE_LAKEHOUSE_BUCKET": lakehouse.settings.lakehouse_bucket,
        "RAGFORGE_LAKEHOUSE_BATCH_ENTITIES": "2",
    }

    def kill_during_batch(batch: int) -> None:
        log = tmp_path / f"killed-{batch}.log"
        with log.open("wb") as output:
            process = subprocess.Popen(
                [sys.executable, str(WORKER)],
                env={**environment, "RAGFORGE_TEST_HANG_BATCH": str(batch)},
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        try:
            deadline = time.monotonic() + DEADLINE_SECONDS
            while b"HANGING" not in log.read_bytes():
                assert process.poll() is None and time.monotonic() < deadline, log.read_text(
                    "utf-8", errors="replace"
                )[-3000:]
                time.sleep(0.1)
        finally:
            process.kill()
            process.wait(10)

    def live_chunks() -> int:
        """Rows of the live table, whether or not a commit names them."""

        return int(lakehouse.table("chunks").scan().to_arrow().num_rows)

    # Killed during the very first batch: the rows are appended and no commit exists.
    kill_during_batch(1)
    assert lakehouse.head() is None and live_chunks() == 2
    assert query(engine, "SELECT count(*) FROM lakehouse_exports") == [(0,)]
    # The next process clears them, commits one batch, and is killed in the second.
    kill_during_batch(2)
    durable = lakehouse.head()
    assert durable is not None and durable.tables["chunks"].row_count == 2
    assert live_chunks() == 3

    batches_of(lakehouse, 2)
    report = LakehouseSync(lakehouse).sync()

    assert report.complete and report.exported["chunks"] == 1
    assert len(assert_mirrors(lakehouse)["chunks"]) == 3


def test_a_damaged_artifact_is_left_out_alone_and_exported_after_repair(
    lakehouse: Lakehouse,
    corpus: dict[str, tuple[UUID, UUID]],
    normalization: NormalizationService,
) -> None:
    engine = lakehouse.engine
    # The oldest record, so it is in the first batch together with a readable one.
    [(damaged, uri)] = query(
        engine,
        "SELECT normalization_id, storage_uri FROM normalized_documents "
        "ORDER BY created_at, normalization_id LIMIT 1",
    )
    lakehouse.objects.remove_object(*split_uri(uri))
    batches_of(lakehouse, 2)
    sync = LakehouseSync(lakehouse)

    with pytest.raises(ArtifactIntegrityError) as raised:
        sync.sync()

    message = str(raised.value)
    assert message.startswith("1 Silver artifact(s)") and str(damaged) in message
    assert "ragforge reconcile --repair" in message
    head = lakehouse.head()
    assert head is not None and not head.complete
    stored = in_lakehouse(lakehouse)
    assert len(stored["normalized_documents"]) == 2
    assert str(damaged) not in {r["normalization_id"] for r in stored["normalized_documents"]}
    assert len(stored["chunks"]) == len(stored["corpus_sets"]) == 3
    assert query(
        engine,
        "SELECT r.status, a.error_type, a.error_message FROM pipeline_runs r "
        "JOIN stage_attempts a USING (run_id) WHERE r.stage = 'lakehouse_sync'",
    ) == [("failed", "ArtifactIntegrityError", message)]
    with pytest.raises(ArtifactIntegrityError):
        sync.sync()
    assert lakehouse.head() == head

    assert normalization.restore_artifact(damaged)
    report = sync.sync()
    assert report.complete and report.exported["normalized_documents"] == 1
    assert_mirrors(lakehouse)


@pytest.fixture
def second_batch_fails_once(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """The second batch commit fails after its Iceberg writes. Yields the commits tried."""

    tried: list[int] = []
    commit = WriteSession.commit

    def fail_once(self: WriteSession, **arguments: Any) -> Any:
        tried.append(self.commit_id)
        if len(tried) == 2:
            raise LakehouseUnavailableError("object storage failed")
        return commit(self, **arguments)

    monkeypatch.setattr(WriteSession, "commit", fail_once)
    yield tried


def test_a_retry_continues_after_the_last_durable_batch(
    lakehouse: Lakehouse,
    corpus: dict[str, tuple[UUID, UUID]],
    second_batch_fails_once: list[int],
) -> None:
    batches_of(lakehouse, 2)
    delays: list[float] = []

    report = LakehouseSync(lakehouse, sleep=delays.append).sync()

    assert len(delays) == 1
    assert query(
        lakehouse.engine,
        "SELECT status FROM stage_attempts WHERE run_id = :run ORDER BY attempt_number",
        run=report.run_id,
    ) == [("failed",), ("succeeded",)]
    # The report covers both attempts: every commit, and every record once.
    assert report.commits == [c.commit_id for c in reversed(lakehouse.commits())]
    assert second_batch_fails_once[0] in report.commits
    assert second_batch_fails_once[1] not in report.commits
    stored = assert_mirrors(lakehouse)
    assert report.exported["chunks"] == 3 and report.rows["chunks"] == len(stored["chunks"]) == 3
    assert report.complete and report.outcome == "created"


def test_a_sync_refuses_tables_that_need_an_evolution(
    lakehouse: Lakehouse, ingestion: IngestionService
) -> None:
    version_one = Lakehouse(
        ingestion.engine,
        ingestion.objects,
        lakehouse.settings,
        [definition.at_version(1) for definition in TABLES],
    )
    # An empty platform: the tables are created, and they have nothing to lack.
    first = LakehouseSync(version_one).sync()
    assert first.outcome == "created" and first.complete
    head, objects = lakehouse.head(), objects_of(lakehouse)

    with pytest.raises(ConflictError, match=r"normalized_documents \(version 1\).*evolve"):
        LakehouseSync(lakehouse).sync()

    assert lakehouse.head() == head and objects_of(lakehouse) == objects
    assert head is not None and head.tables["normalized_documents"].schema_version == 1
