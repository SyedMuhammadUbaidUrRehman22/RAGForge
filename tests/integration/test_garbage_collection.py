"""Garbage collection of vectors and postings that only inactive sets use (ADR-015)."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.pipeline import Services
from ragforge.orchestration.reconciliation import Finding, Reconciler
from ragforge.orchestration.sequential import build_files
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.garbage import CONTENT_LOCK, GarbageCollector, share_content

pytestmark = pytest.mark.integration

ALPHA_V1 = "# Alpha\n\nThe first version of alpha mentions lighthouses.\n"
ALPHA_V2 = "# Alpha\n\nThe second version of alpha mentions harbours.\n"
SHARED = "# Twin\n\nBeta and its copy share one vector and one set of postings.\n"
# alpha's first version and the deleted beta each have one embedding and one lexical index set.
GARBAGE_KINDS = {
    "inactive_embedding_set": 2,
    "inactive_lexical_index_set": 2,
    "unreferenced_vectors": 1,
    "unreferenced_lexical_texts": 1,
}


@pytest.fixture
def services(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    lexical: LexicalIndexService,
) -> Services:
    return Services(ingestion, normalization, chunking, embedding, indexing, lexical)


@pytest.fixture
def reconciler(services: Services) -> Reconciler:
    # The indexing settings carry the test's Qdrant collection prefix.
    return Reconciler(services, services.indexing.settings, sleep=lambda _: None)


@pytest.fixture
def cli(services: Services) -> Iterator[CliRunner]:
    with (
        patch("ragforge.cli.get_settings", return_value=services.indexing.settings),
        patch.object(Services, "from_settings", return_value=services),
        patch.object(Services, "close"),
    ):
        yield CliRunner()


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    bodies = {"alpha.md": ALPHA_V1, "beta.md": SHARED, "copy.md": SHARED}
    paths = {}
    for name, body in bodies.items():
        paths[name] = tmp_path / name
        paths[name].write_text(body)
    return paths


def rows(engine: Engine, sql: str, **parameters: Any) -> set[Any]:
    with engine.connect() as connection:
        return set(connection.scalars(text(sql), parameters))


def texts_of(engine: Engine, current: bool) -> set[str]:
    """Chunk text digests of current versions of active documents, or of every other chunk."""

    return rows(
        engine,
        "SELECT c.text_sha256 FROM chunks c JOIN documents d ON d.document_id = c.document_id "
        "WHERE (d.lifecycle_state = 'active' AND d.current_version_id = c.version_id) = :current",
        current=current,
    )


def chunk_set_of(engine: Engine, document: UUID, version: UUID | None = None) -> UUID:
    """The chunk set of a version, by default the document's current one."""

    [chunk_set] = rows(
        engine,
        "SELECT s.chunk_set_id FROM chunk_sets s JOIN documents d USING (document_id) "
        "WHERE s.document_id = :d AND s.version_id = COALESCE(:v, d.current_version_id)",
        d=document,
        v=version,
    )
    return UUID(str(chunk_set))


def kinds(findings: list[Finding]) -> dict[str, int]:
    counted: dict[str, int] = {}
    for finding in findings:
        counted[finding.kind] = counted.get(finding.kind, 0) + 1
    return counted


def supersede_and_delete(services: Services, files: dict[str, Path]) -> tuple[UUID, UUID, UUID]:
    """Build everything, supersede alpha's first version, and delete beta but not its copy."""

    ids = {
        Path(build.path).name: UUID(build.document_id)
        for build in build_files(services, list(files.values()))
    }
    files["alpha.md"].write_text(ALPHA_V2)
    build_files(services, [files["alpha.md"]])
    services.ingestion.delete_document(ids["beta.md"])
    return ids["alpha.md"], ids["beta.md"], ids["copy.md"]


def app_services(services: Services) -> tuple[Any, ...]:
    retrieval = RetrievalService(
        services.engine, services.indexing.client, services.indexing.settings
    )
    return (
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )


def test_garbage_check_collects_inactive_sets_then_sweeps_what_only_they_used(
    files: dict[str, Path], services: Services, reconciler: Reconciler, cli: CliRunner
) -> None:
    alpha, beta, copy = supersede_and_delete(services, files)
    engine = services.engine
    current, inactive = texts_of(engine, True), texts_of(engine, False)
    swept = inactive - current
    # beta's text is also its copy's, so the sweep must keep it.
    assert swept and inactive & current
    collected = rows(
        engine,
        "SELECT CAST(e.embedding_set_id AS text) FROM embedding_sets e "
        "JOIN documents d ON d.document_id = e.document_id "
        "WHERE d.lifecycle_state <> 'active' OR d.current_version_id <> e.version_id",
    )
    assert len(collected) == 2

    # Within the default retention (7 days) nothing is garbage yet.
    assert reconciler.reconcile(checks=["garbage"]).clean

    # A report lists what a repair would delete, and deletes nothing.
    report = cli.invoke(app, ["reconcile", "--check", "garbage", "--garbage-retention", "0"])
    assert report.exit_code == 1, report.output
    assert '"kind":"unreferenced_vectors"' in report.output
    found = reconciler.reconcile(checks=["garbage"], garbage_retention_seconds=0)
    assert kinds(found.findings) == GARBAGE_KINDS, found.findings
    inactive_sets = [f for f in found.findings if f.kind.startswith("inactive")]
    assert {f.document_id for f in inactive_sets} == {alpha, beta}
    assert {f.count for f in found.findings if f.kind.startswith("unreferenced")} == {len(swept)}
    assert {"deleted document" in f.detail for f in inactive_sets} == {True, False}
    assert rows(engine, "SELECT text_sha256 FROM embedding_vectors") == current | inactive

    repaired = reconciler.reconcile(repair=True, checks=["garbage"], garbage_retention_seconds=0)
    assert repaired.repaired_count == repaired.finding_count == sum(GARBAGE_KINDS.values())
    assert all(f.repair_error is None for f in repaired.findings)
    assert rows(engine, "SELECT text_sha256 FROM embedding_vectors") == current
    assert rows(engine, "SELECT text_sha256 FROM lexical_texts") == current
    assert rows(engine, "SELECT DISTINCT text_sha256 FROM lexical_postings") == current
    kept = {chunk_set_of(engine, alpha), chunk_set_of(engine, copy)}
    assert rows(engine, "SELECT chunk_set_id FROM embedding_sets") == kept
    assert rows(engine, "SELECT chunk_set_id FROM lexical_index_sets") == kept
    assert not rows(
        engine,
        "SELECT edge_id FROM lineage_edges WHERE child_id = ANY(:ids) OR parent_id = ANY(:ids)",
        ids=sorted(collected),
    )
    assert reconciler.reconcile(checks=["garbage"], garbage_retention_seconds=0).clean

    # The vectors check purges the collected sets' points; then every check is clean.
    everything = reconciler.reconcile(repair=True, garbage_retention_seconds=0)
    assert kinds(everything.findings) == {"stale_points": 2}, everything.findings
    assert everything.repaired_count == 2
    assert reconciler.reconcile(garbage_retention_seconds=0).clean

    retrieval = RetrievalService(engine, services.indexing.client, services.indexing.settings)
    for method in ("bm25", "vector"):
        hits = retrieval.retrieve(
            RetrievalRequest(query="alpha harbours beta copy", method=method), record=False
        ).hits
        assert {hit.document_id for hit in hits} == {alpha, copy}

    # Restoring the old version rebuilds its sets, embedding only the swept texts.
    files["alpha.md"].write_text(ALPHA_V1)
    [restored] = build_files(services, [files["alpha.md"]])
    assert restored.stages["ingestion"] == "unchanged"
    assert {restored.stages[s] for s in ("lexical_indexing", "embedding", "indexing")} == {
        "created"
    }
    [embedding_set] = services.embedding.embedding_sets(chunk_set_of(engine, alpha))
    assert embedding_set.new_vector_count == len(swept)
    hits = retrieval.retrieve(RetrievalRequest(query="lighthouses", method="bm25"), record=False)
    assert [hit.document_id for hit in hits.hits] == [alpha]


def test_a_set_whose_version_is_current_again_is_not_collected(
    files: dict[str, Path], services: Services
) -> None:
    alpha, _, _ = supersede_and_delete(services, files)
    engine = services.engine
    [old_version] = rows(
        engine,
        "SELECT v.version_id FROM document_versions v JOIN documents d USING (document_id) "
        "WHERE v.document_id = :d AND v.version_id <> d.current_version_id",
        d=alpha,
    )
    old_set = chunk_set_of(engine, alpha, old_version)
    collector = GarbageCollector(engine, retention_seconds=0)
    [inactive] = [s for s in collector.inactive_embedding_sets() if s.document_id == alpha]
    assert not inactive.document_deleted
    assert not GarbageCollector(engine, retention_seconds=3600).inactive_embedding_sets()

    # Re-ingesting the old content makes the old version current before collection runs.
    files["alpha.md"].write_text(ALPHA_V1)
    services.ingestion.ingest_file(files["alpha.md"])
    analyzer = services.lexical.analyzer.analyzer_version
    assert not collector.collect_embedding_set(inactive.embedding_set_id)
    assert not collector.collect_lexical_index_set(old_set, analyzer)
    assert services.embedding.embedding_set(inactive.embedding_set_id)
    assert rows(engine, "SELECT 1 FROM lexical_index_sets WHERE chunk_set_id = :s", s=old_set)

    with TestClient(create_app(*app_services(services))) as client:
        refused = client.post("/reconciliation", json={"garbage_retention_seconds": -1})
        report = client.post(
            "/reconciliation",
            json={"checks": ["garbage"], "garbage_retention_seconds": 0, "repair": True},
        )
    assert refused.status_code == 422
    assert report.status_code == 200, report.text
    # Now the second version is the inactive one, and the first keeps its sets.
    assert {f["kind"] for f in report.json()["findings"]} == set(GARBAGE_KINDS)
    assert report.json()["repaired_count"] == report.json()["finding_count"]
    assert services.embedding.embedding_set(inactive.embedding_set_id)
    assert rows(engine, "SELECT 1 FROM lexical_index_sets WHERE chunk_set_id = :s", s=old_set)


def test_writers_restore_vectors_and_texts_a_sweep_removed_after_they_read_them(
    files: dict[str, Path], services: Services
) -> None:
    alpha, _, _ = supersede_and_delete(services, files)
    engine = services.engine
    collector = GarbageCollector(engine, retention_seconds=0)
    for embedding_set in collector.inactive_embedding_sets():
        assert collector.collect_embedding_set(embedding_set.embedding_set_id)
    for index_set in collector.inactive_lexical_index_sets():
        assert collector.collect_lexical_index_set(index_set.chunk_set_id, index_set.analyzer)
    # The old version's own vectors and texts are now unused but not yet swept.
    [unused_vectors] = collector.unreferenced_vectors()
    [unused_texts] = collector.unreferenced_texts()
    files["alpha.md"].write_text(ALPHA_V1)
    services.ingestion.ingest_file(files["alpha.md"])
    chunk_set = chunk_set_of(engine, alpha)

    embedding, swept = services.embedding, []

    def sweep_then_generate(model: Any, batch: list[str]) -> list[list[float]]:
        assert batch == []  # every vector was cached when the set's texts were read
        swept.append(collector.sweep_vectors(unused_vectors.model_id))
        return []

    with patch.object(embedding, "_generate", side_effect=sweep_then_generate):
        embedded = embedding.embed(chunk_set)
    assert swept == [unused_vectors.count]
    assert embedded.outcome == "created" and embedded.embedding_set_id is not None
    assert embedded.new_vector_count == unused_vectors.count
    assert len(embedding.vectors(embedded.embedding_set_id)) == embedded.vector_count

    known, calls = LexicalIndexService._known, []

    def known_then_sweep(connection: Any, analyzer: str, digests: Any) -> set[str]:
        found = known(connection, analyzer, digests)
        if not calls:
            calls.append(collector.sweep_texts(analyzer))
        return found

    with patch.object(LexicalIndexService, "_known", side_effect=known_then_sweep):
        indexed = services.lexical.index(chunk_set)
    assert calls == [unused_texts.count] and indexed.outcome == "created"
    assert indexed.new_text_count == unused_texts.count
    digests = rows(engine, "SELECT text_sha256 FROM chunks WHERE chunk_set_id = :s", s=chunk_set)
    assert digests <= rows(engine, "SELECT text_sha256 FROM lexical_texts")
    assert digests <= rows(engine, "SELECT DISTINCT text_sha256 FROM lexical_postings")


def test_set_writers_and_sweeps_exclude_each_other(database: Engine) -> None:
    lock = {"key": CONTENT_LOCK}
    with database.begin() as writer:
        share_content(writer)
        with database.begin() as other_writer:
            assert other_writer.scalar(text("SELECT pg_try_advisory_xact_lock_shared(:key)"), lock)
        with database.begin() as sweeper:
            assert not sweeper.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), lock)
    with database.begin() as sweeper:
        assert sweeper.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), lock)


def test_garbage_collection_migration_downgrades_and_reapplies(database: Engine) -> None:
    index = (
        "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() "
        "AND indexname = 'ix_lexical_postings_text'"
    )
    with database.begin() as connection:
        assert connection.scalar(text(index))
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0007")
        assert not connection.scalar(text(index))
        command.upgrade(config, "head")
        assert connection.scalar(text(index))
