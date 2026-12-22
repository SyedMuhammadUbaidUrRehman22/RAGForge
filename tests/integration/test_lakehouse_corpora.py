"""The corpus of a past evaluation is reproduced from the lakehouse, or said to be lost."""

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import orjson
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import Engine, text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

import pyarrow as pa
from conftest import record_run
from lakehouse_support import build_document, export_all

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.evaluation.retrieval import EvaluationReport, RetrievalEvaluator, load_dataset
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse import extract
from ragforge.lakehouse.corpora import EvaluationCorpora
from ragforge.lakehouse.ledger import pending_entities, record_exports
from ragforge.lakehouse.query import query
from ragforge.lakehouse.store import Lakehouse
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.parsers import ParserRegistry
from ragforge.processing.parsers.markdown import MarkdownParser
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.garbage import GarbageCollector

pytestmark = pytest.mark.integration

# Characters outside the Basic Multilingual Plane make offsets in code points matter.
KEEP = "# Keep\n\n" + "\n\n".join(
    f"Paragraph {number} about lighthouses \U0001d518 and their keepers." for number in range(60)
)


def bm25_service(ingestion: IngestionService) -> RetrievalService:
    """BM25 never calls the vector store, so this service needs none."""

    return RetrievalService(ingestion.engine, cast(QdrantClient, object()), ingestion.settings)


def evaluate(service: RetrievalService, directory: Path, *methods: str) -> list[EvaluationReport]:
    """Record one evaluation per method, asking about `keep.md`."""

    dataset = directory / "questions.jsonl"
    line = {"id": "q1", "question": "lighthouses", "documents": ["keep.md"]}
    dataset.write_bytes(orjson.dumps(line))
    requests = [RetrievalRequest.model_validate({"query": "-", "method": m}) for m in methods]
    return RetrievalEvaluator(service).evaluate(load_dataset(dataset, directory), requests, k=3)


def evaluation_id(report: EvaluationReport) -> UUID:
    assert report.evaluation_run_id is not None
    return report.evaluation_run_id


def corpus_digest(service: RetrievalService, method: str) -> str:
    plan = service.plan(RetrievalRequest.model_validate({"query": "-", "method": method}))
    with service.engine.connect() as connection:
        return service.corpus(connection, plan).digest


def corpus_chunks(engine: Engine) -> list[tuple[str, str]]:
    """(chunk ID, text) of the current versions of active documents, in export order."""

    with engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT c.chunk_id, c.text FROM chunks c "
                "JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id "
                "JOIN documents d ON d.document_id = s.document_id "
                "AND d.current_version_id = s.version_id AND d.lifecycle_state = 'active' "
                "ORDER BY CAST(s.chunk_set_id AS text), c.chunk_index"
            )
        )
        return [(str(row.chunk_id), row.text) for row in rows]


def collect_garbage(engine: Engine) -> None:
    collector = GarbageCollector(engine, retention_seconds=0)
    for embedded in collector.inactive_embedding_sets():
        collector.collect_embedding_set(embedded.embedding_set_id)
    for indexed in collector.inactive_lexical_index_sets():
        collector.collect_lexical_index_set(indexed.chunk_set_id, indexed.analyzer)
    for vectors in collector.unreferenced_vectors():
        collector.sweep_vectors(vectors.model_id)
    for texts in collector.unreferenced_texts():
        collector.sweep_texts(texts.analyzer)


def count(engine: Engine, table: str) -> int:
    with engine.connect() as connection:
        return int(connection.scalar(text(f"SELECT count(*) FROM {table}")) or 0)


def export_evaluations_only(lakehouse: Lakehouse) -> LakehouseCommit:
    """A batched sync's first commit: the state tables and evaluations, no chunks yet."""

    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        with extract.snapshot(lakehouse.engine) as (connection, moment):
            for name in ("documents", "corpus_sets"):
                rows = getattr(extract, name)(connection)
                digest = extract.content_digest(lakehouse.definitions[name], rows)
                session.replace_all(name, rows, digest)
            exported = pending_entities(connection, "evaluation_results", 100)
            session.append("evaluation_results", extract.evaluation_results(connection, exported))
        return session.commit(
            complete=False,
            source_time=moment,
            record=lambda connection, number: record_exports(
                connection, "evaluation_results", exported, number
            ),
        )


def test_an_evaluated_corpus_is_reproduced_after_it_changed_and_was_collected(
    tmp_path: Path,
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = ingestion.engine
    bodies = {
        "keep.md": KEEP,
        "edit.md": "# Edit\n\nThe first version mentions lighthouses.",
        "drop.md": "# Drop\n\nThis document about lighthouses is deleted later.",
    }
    documents = {}
    for name, body in bodies.items():
        documents[name], chunk_set = build_document(ingestion, tmp_path / name, body)
        embedded = embedding.embed(chunk_set).embedding_set_id
        assert embedded is not None
        indexing.index(embedded)
    service = RetrievalService(engine, indexing.client, indexing.settings)
    reports = evaluate(service, tmp_path, "bm25", "vector")
    bm25, vector = (evaluation_id(report) for report in reports)
    expected = corpus_chunks(engine)
    first = export_all(lakehouse)

    reads: list[str] = []
    read = lakehouse.read

    def counted(commit: LakehouseCommit, name: str, *args: Any) -> pa.Table:
        reads.append(name)
        return read(commit, name, *args)

    corpora = EvaluationCorpora(lakehouse)
    monkeypatch.setattr(lakehouse, "read", counted)
    pins = {pin.evaluation_run_id: pin for pin in corpora.pin_pending()}
    monkeypatch.undo()
    # Two evaluations of one snapshot read each of its tables once.
    assert sorted(reads) == ["chunks", "corpus_sets", "documents", "normalized_documents"]
    assert {(pin.status, pin.commit_id) for pin in pins.values()} == {("pinned", first.commit_id)}
    assert pins[bm25].model_id is None and pins[vector].model_id is not None
    assert pins[vector].analyzer == DEFAULT_ANALYZER.analyzer_version
    assert (pins[bm25].chunk_set_count, pins[bm25].chunk_count) == (3, len(expected))
    assert corpora.pin(bm25) == pins[bm25]
    monkeypatch.setattr(lakehouse, "exclusive", lambda: pytest.fail("nothing to lock for"))
    assert corpora.pin_pending() == []
    monkeypatch.undo()

    # One document changes, one is deleted, one is added, and the old indexes are collected.
    build_document(ingestion, tmp_path / "edit.md", "# Edit\n\nThe second version does not.")
    ingestion.delete_document(documents["drop.md"])
    build_document(ingestion, tmp_path / "new.md", "# New\n\nLighthouses again.")
    index_sets = count(engine, "lexical_index_sets"), count(engine, "embedding_sets")
    collect_garbage(engine)
    assert count(engine, "lexical_index_sets") == index_sets[0] - 2
    assert count(engine, "embedding_sets") == index_sets[1] - 2
    second = export_all(lakehouse)

    for report, method in zip(reports, ("bm25", "vector"), strict=True):
        assert corpus_digest(service, method) != report.corpus_sha256
        reproduced = corpora.reproduce(evaluation_id(report))
        assert reproduced.corpus_sha256 == report.corpus_sha256
        assert (reproduced.commit_id, reproduced.source_time) == (
            first.commit_id,
            first.source_time,
        )
        assert (reproduced.documents, reproduced.chunk_sets) == (3, 3)
        assert reproduced.chunks == len(expected) and reproduced.tokens > reproduced.chunks

    output = tmp_path / "export" / "corpus.jsonl"
    output.parent.mkdir()
    exported = corpora.export(vector, output)
    assert exported == corpora.reproduce(vector)
    lines = [orjson.loads(line) for line in output.read_bytes().splitlines()]
    assert [(line["chunk_id"], line["text"]) for line in lines] == expected
    assert sum(line["token_count"] for line in lines) == exported.tokens
    assert {(line["title"], line["source_uri"].rsplit("/", 1)[-1]) for line in lines} == {
        ("Keep", "keep.md"),
        ("Edit", "edit.md"),
        ("Drop", "drop.md"),
    }
    assert list(output.parent.iterdir()) == [output]

    active = "SELECT document_id FROM documents WHERE lifecycle_state = 'active'"
    then = query(lakehouse, active, corpora.commit_of(bm25)).column("document_id").to_pylist()
    now = query(lakehouse, active, second).column("document_id").to_pylist()
    assert str(documents["drop.md"]) in then and str(documents["drop.md"]) not in now

    # Tags keep the pinned snapshots, whoever runs expiry.
    def expire(name: str) -> None:
        snapshot = first.tables[name].snapshot_id
        lakehouse.table(name).maintenance.expire_snapshots().by_id(snapshot).commit()

    for name in ("documents", "corpus_sets"):
        assert second.tables[name].snapshot_id != first.tables[name].snapshot_id
        with pytest.raises(ValueError, match="protected"):
            expire(name)
        table = lakehouse.table(name)
        later = datetime.now(UTC) + timedelta(days=1)
        table.maintenance.expire_snapshots().older_than(later).commit()
    assert corpora.reproduce(bm25).chunks == len(expected)

    with pytest.raises(ValueError, match="note"):
        corpora.release(bm25, "  ")
    released = corpora.release(bm25, "superseded by a newer evaluation")
    assert (released.status, released.note) == ("released", "superseded by a newer evaluation")
    assert released.commit_id == first.commit_id
    with pytest.raises(ValueError, match="protected"):  # the other evaluation still holds it
        expire("documents")
    for call in (corpora.reproduce, corpora.commit_of):
        with pytest.raises(ConflictError, match="released"):
            call(bm25)
    with pytest.raises(ConflictError, match="released"):
        corpora.release(bm25, "again")
    corpora.release(vector, "no longer needed")
    expire("documents")
    assert (
        lakehouse.table("documents").metadata.snapshot_by_id(first.tables["documents"].snapshot_id)
        is None
    )
    assert [pin.status for pin in corpora.pins()] == ["released", "released"]


def test_an_evaluation_is_pinned_only_to_a_commit_that_holds_its_corpus(
    tmp_path: Path,
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = bm25_service(ingestion)

    def version(number: int) -> None:
        body = f"# Keep\n\nVersion {number} about lighthouses."
        build_document(ingestion, tmp_path / "keep.md", body)

    def evaluated() -> UUID:
        return evaluation_id(evaluate(service, tmp_path, "bm25")[0])

    version(1)
    before = export_all(lakehouse)
    ran_then_changed = evaluated()  # only the commit before its export shows version 1
    version(2)
    export_all(lakehouse)
    ran_then_synced = evaluated()
    third = export_all(lakehouse)
    version(3)
    lost = evaluated()  # version 3 is never exported
    version(4)
    export_all(lakehouse)

    corpora = EvaluationCorpora(lakehouse)
    with pytest.raises(NotFoundError):
        corpora.reproduce(ran_then_synced)  # not pinned yet

    def crash(*args: Any) -> None:
        raise RuntimeError("killed between the tags and the pin")

    monkeypatch.setattr(EvaluationCorpora, "_insert", crash)
    with pytest.raises(RuntimeError):
        corpora.pin_pending()
    monkeypatch.undo()
    assert corpora.pins() == []
    stray = f"evaluation-{ran_then_changed}"
    assert stray in lakehouse.table("chunks").metadata.refs

    pins = {pin.evaluation_run_id: pin for pin in corpora.pin_pending()}
    assert {key: (pin.status, pin.commit_id) for key, pin in pins.items()} == {
        ran_then_changed: ("pinned", before.commit_id),
        ran_then_synced: ("pinned", third.commit_id),
        lost: ("diverged", None),
    }
    assert pins[lost].chunk_count is None and pins[lost].note
    for name, state in before.tables.items():
        assert lakehouse.table(name).metadata.refs[stray].snapshot_id == state.snapshot_id
    assert f"evaluation-{lost}" not in lakehouse.table("chunks").metadata.refs
    assert corpora.reproduce(ran_then_changed).commit_id == before.commit_id
    for call in (corpora.reproduce, corpora.commit_of):
        with pytest.raises(ConflictError, match="diverged"):
            call(lost)
    with pytest.raises(ConflictError, match="diverged"):
        corpora.release(lost, "nothing to give up")
    unknown = uuid4()
    for call in (corpora.pin, corpora.reproduce, corpora.commit_of):
        with pytest.raises(NotFoundError):
            call(unknown)
    with pytest.raises(NotFoundError):
        corpora.release(unknown, "unknown")


def test_an_evaluation_stays_pending_until_a_commit_has_its_chunks(
    tmp_path: Path, lakehouse: Lakehouse, ingestion: IngestionService
) -> None:
    build_document(ingestion, tmp_path / "keep.md", KEEP)
    export_all(lakehouse)
    build_document(ingestion, tmp_path / "other.md", "# Other\n\nMore about lighthouses.")
    [report] = evaluate(bm25_service(ingestion), tmp_path, "bm25")
    # Its state tables give the recorded digest, but the new chunks are not there yet.
    partial = export_evaluations_only(lakehouse)
    corpora = EvaluationCorpora(lakehouse)
    assert corpora.pin_pending() == []
    assert corpora.pins() == []

    completed = export_all(lakehouse)
    assert completed.commit_id > partial.commit_id
    [pin] = corpora.pin_pending()
    assert (pin.status, pin.commit_id) == ("pinned", completed.commit_id)
    assert corpora.reproduce(evaluation_id(report)).documents == 2


class NewerMarkdownParser(MarkdownParser):
    version = 2


def test_the_latest_silver_artifact_of_a_version_is_the_one_reproduced(
    tmp_path: Path,
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    chunking: ChunkingService,
    lexical: LexicalIndexService,
) -> None:
    registry = ParserRegistry()
    registry.register(NewerMarkdownParser(), default_for=("text/markdown",))
    reparse = NormalizationService(
        ingestion.engine, ingestion.objects, ingestion.settings, registry=registry
    )
    pairs = []
    for name in ("keep.md", "tie.md"):
        body = f"# {name}\n\nAbout lighthouses."
        document, _ = build_document(ingestion, tmp_path / name, body)
        normalization = reparse.normalize(document).normalization_id
        assert normalization is not None
        chunk_set = chunking.chunk(normalization).chunk_set_id
        assert chunk_set is not None
        lexical.index(chunk_set)
        with ingestion.engine.connect() as connection:
            pairs.append(
                connection.scalars(
                    text(
                        "SELECT normalization_id FROM normalized_documents "
                        "WHERE document_id = :id ORDER BY normalization_id"
                    ),
                    {"id": document},
                ).all()
            )
    (smaller, larger), tie = pairs
    with ingestion.engine.begin() as connection:
        # The time decides first: here it disagrees with the order of the IDs.
        for normalization, year in (
            (smaller, 2030),
            (larger, 2020),
            (tie[0], 2025),
            (tie[1], 2025),
        ):
            connection.execute(
                text(
                    "UPDATE normalized_documents SET created_at = make_timestamptz"
                    "(:year, 1, 1, 0, 0, 0) WHERE normalization_id = :id"
                ),
                {"year": year, "id": normalization},
            )
    service = bm25_service(ingestion)
    [report] = evaluate(service, tmp_path, "bm25")
    export_all(lakehouse)
    corpora = EvaluationCorpora(lakehouse)
    [pin] = corpora.pin_pending()
    assert (pin.status, pin.chunk_set_count) == ("pinned", 2)
    output = tmp_path / "corpus.jsonl"
    corpora.export(evaluation_id(report), output)
    exported = {orjson.loads(line)["chunk_id"] for line in output.read_bytes().splitlines()}
    with ingestion.engine.connect() as connection:
        chosen = connection.scalars(
            text(
                "SELECT c.chunk_id FROM chunks c JOIN chunk_sets s "
                "ON s.chunk_set_id = c.chunk_set_id WHERE s.normalization_id = ANY(:ids)"
            ),
            {"ids": [smaller, tie[1]]},
        ).all()
    assert exported == {str(chunk) for chunk in chosen}


Rows = list[dict[str, Any]]


def _rehashed(row: dict[str, Any]) -> dict[str, Any]:
    altered = row["text"].upper()
    return {**row, "text": altered, "text_sha256": hashlib.sha256(altered.encode()).hexdigest()}


TAMPERING: list[tuple[str, Callable[[Rows], Rows], str]] = [
    ("chunks", lambda rows: [{**rows[0], "text": "forged"}, *rows[1:]], "text digest"),
    ("chunks", lambda rows: [_rehashed(rows[0]), *rows[1:]], "not the recorded slice"),
    (
        "chunks",
        lambda rows: [{**rows[0], "token_count": rows[0]["token_count"] + 1}, *rows[1:]],
        "does not match its recorded digest",
    ),
    ("chunks", lambda rows: [{**rows[0], "token_count": 0}, *rows[1:]], "not a valid chunk"),
    ("chunks", lambda rows: [*rows, rows[0]], "chunks in lakehouse commit"),
    ("normalized_documents", lambda rows: [], "is missing"),
    (
        "corpus_sets",
        lambda rows: [{**row, "lexical_analyzers": []} for row in rows],
        "no longer reproduces",
    ),
]


def test_data_that_differs_from_what_was_evaluated_is_reported(
    tmp_path: Path,
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_document(ingestion, tmp_path / "keep.md", KEEP)
    [report] = evaluate(bm25_service(ingestion), tmp_path, "bm25")
    evaluation = evaluation_id(report)
    export_all(lakehouse)
    corpora = EvaluationCorpora(lakehouse)
    corpora.pin_pending()
    output = tmp_path / "corpus.jsonl"
    output.write_text("an earlier export", encoding="utf-8")
    read = lakehouse.read

    for table, change, message in TAMPERING:

        def tampered(
            commit: LakehouseCommit, name: str, *args: Any, table=table, change=change
        ) -> pa.Table:
            rows = read(commit, name, *args)
            if name != table:
                return rows
            return pa.Table.from_pylist(change(rows.to_pylist()), schema=rows.schema)

        monkeypatch.setattr(lakehouse, "read", tampered)
        with pytest.raises(ArtifactIntegrityError, match=message) as raised:
            corpora.export(evaluation, output)
        assert "lighthouses" not in str(raised.value).lower()
    assert output.read_text(encoding="utf-8") == "an earlier export"
