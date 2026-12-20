"""PostgreSQL-derived state metrics against a real schema, through the Prometheus text format."""

import time
from io import BytesIO
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
from prometheus_client import generate_latest
from prometheus_client.parser import text_string_to_metric_families
from prometheus_client.registry import CollectorRegistry
from sqlalchemy import Engine, text
from urllib3.exceptions import ProtocolError

from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.observability.state import (
    BACKLOG_STAGES,
    KNOWN_STAGES,
    STATE_METRICS,
    register_state_metrics,
    unregister_state_metrics,
)
from ragforge.orchestration.history import RunHistory
from ragforge.orchestration.pipeline import DocumentPipeline, Services, Stage
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService

pytestmark = pytest.mark.integration

Samples = dict[tuple[str, tuple[tuple[str, str], ...]], float]


def upload(ingestion: IngestionService, name: str, data: bytes) -> IngestionResult:
    return ingestion.ingest(BytesIO(data), "upload", upload_uri(name), name)


class Scraper:
    """Scrapes a fresh registry the way Prometheus would, bypassing every cache."""

    def __init__(self, engine: Engine, ingestion: IngestionService) -> None:
        self.registry = CollectorRegistry()
        self.collector = register_state_metrics(
            engine,
            ingestion.settings,
            self.registry,
            cache_seconds=0,
            storage_cache_seconds=0,
        )

    def scrape(self) -> Samples:
        samples: Samples = {}
        for family in text_string_to_metric_families(generate_latest(self.registry).decode()):
            for sample in family.samples:
                samples[(sample.name, tuple(sorted(sample.labels.items())))] = sample.value
        return samples


def value(samples: Samples, name: str, **labels: str) -> float:
    return samples[(name, tuple(sorted(labels.items())))]


def backlog(samples: Samples) -> dict[str, int]:
    return {
        stage: int(value(samples, "ragforge_backlog_documents", stage=stage))
        for stage in BACKLOG_STAGES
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
def scraper(database: Engine, ingestion: IngestionService) -> Scraper:
    return Scraper(database, ingestion)


def test_empty_schema_exposes_zeroed_families_without_error(scraper: Scraper) -> None:
    samples = scraper.scrape()
    assert value(samples, "ragforge_state_scrape_success") == 1
    assert value(samples, "ragforge_state_scrape_duration_seconds") >= 0
    assert {name for name, _ in samples} <= set(STATE_METRICS)
    for stage in KNOWN_STAGES:
        for status in ("succeeded", "failed"):
            assert (
                value(samples, "ragforge_pipeline_runs_finished_total", stage=stage, status=status)
                == 0
            )
        assert value(samples, "ragforge_pipeline_runs_running", stage=stage) == 0
        assert value(samples, "ragforge_pipeline_open_failures", stage=stage) == 0
        assert value(samples, "ragforge_quarantine_records_total", stage=stage) == 0
    assert not any(
        name == "ragforge_pipeline_last_success_timestamp_seconds" for name, _ in samples
    )
    assert value(samples, "ragforge_documents", lifecycle_state="active") == 0
    assert set(backlog(samples).values()) == {0}
    for layer in ("bronze", "silver", "gold", "vectors"):
        assert value(samples, "ragforge_storage_bytes", layer=layer) == 0
    assert value(samples, "ragforge_stored_records", kind="chunks") == 0
    unregister_state_metrics(scraper.registry)


def test_database_outage_is_reported_as_scrape_failure(ingestion: IngestionService) -> None:
    from sqlalchemy import create_engine

    engine = create_engine(
        "postgresql+psycopg://nobody:nopass@127.0.0.1:1/none",
        connect_args={"connect_timeout": 2},
    )
    registry = CollectorRegistry()
    register_state_metrics(engine, ingestion.settings, registry, cache_seconds=0)
    samples = {
        sample.name: sample.value
        for family in text_string_to_metric_families(generate_latest(registry).decode())
        for sample in family.samples
    }
    assert samples["ragforge_state_scrape_success"] == 0
    assert set(samples) == {
        "ragforge_state_scrape_success",
        "ragforge_state_scrape_duration_seconds",
    }
    engine.dispose()


def test_state_follows_the_pipeline_from_ingestion_to_failures(
    database: Engine,
    ingestion: IngestionService,
    normalization: NormalizationService,
    services: Services,
    scraper: Scraper,
) -> None:
    pipeline = DocumentPipeline(services)
    began = time.time() - 5
    alpha = upload(ingestion, "alpha.md", b"# Alpha\n\nCheckpoints let a resumed pipeline skip.\n")
    beta = upload(ingestion, "beta.md", b"# Beta\n\nBackfills replay a partition safely.\n")
    draft = upload(ingestion, "draft.md", b"<!-- draft: nothing extractable -->\n")
    documents = [alpha.document_id, beta.document_id, draft.document_id]

    samples = scraper.scrape()
    assert value(samples, "ragforge_documents", lifecycle_state="active") == 3
    assert (
        value(
            samples, "ragforge_pipeline_runs_finished_total", stage="ingestion", status="succeeded"
        )
        == 3
    )
    assert (
        value(
            samples, "ragforge_stage_attempts_finished_total", stage="ingestion", status="succeeded"
        )
        == 3
    )
    assert value(samples, "ragforge_stored_records", kind="versions") == 3
    with database.connect() as connection:
        bronze = connection.scalar(text("SELECT sum(size_bytes) FROM document_versions"))
    assert value(samples, "ragforge_storage_bytes", layer="bronze") == bronze > 0
    assert backlog(samples) == {
        "normalization": 3,
        "chunking": 0,
        "lexical_indexing": 0,
        "embedding": 0,
        "indexing": 0,
    }
    last = value(samples, "ragforge_pipeline_last_success_timestamp_seconds", stage="ingestion")
    assert began < last <= time.time() + 5

    for document in documents:
        pipeline.run_stage("normalization", document)
    samples = scraper.scrape()
    # The unparseable draft is quarantined: finished, and it blocks every later stage.
    assert backlog(samples) == {
        "normalization": 0,
        "chunking": 2,
        "lexical_indexing": 0,
        "embedding": 0,
        "indexing": 0,
    }
    assert value(samples, "ragforge_quarantine_records_total", stage="normalization") == 1
    assert (
        value(
            samples,
            "ragforge_pipeline_runs_finished_total",
            stage="normalization",
            status="succeeded",
        )
        == 3
    )
    assert value(samples, "ragforge_stored_records", kind="normalizations") == 2
    with database.connect() as connection:
        silver = connection.scalar(text("SELECT sum(artifact_bytes) FROM normalized_documents"))
    assert value(samples, "ragforge_storage_bytes", layer="silver") == silver > 0

    expected: dict[Stage, dict[str, int]] = {
        "chunking": {"chunking": 0, "lexical_indexing": 2, "embedding": 2, "indexing": 0},
        "lexical_indexing": {"lexical_indexing": 0, "embedding": 2, "indexing": 0},
        "embedding": {"embedding": 0, "indexing": 2},
        "indexing": {"indexing": 0},
    }
    for stage, queues in expected.items():
        for document in documents[:2]:
            pipeline.run_stage(stage, document)
        samples = scraper.scrape()
        assert {k: v for k, v in backlog(samples).items() if k in queues} == queues, stage
    assert set(backlog(samples).values()) == {0}
    with database.connect() as connection:
        gold, chunks, vectors, dimension = connection.execute(
            text(
                "SELECT (SELECT sum(octet_length(text)) FROM chunks),"
                " (SELECT count(*) FROM chunks),"
                " (SELECT count(*) FROM embedding_vectors),"
                " (SELECT max(dimension) FROM embedding_vectors)"
            )
        ).one()
    assert value(samples, "ragforge_storage_bytes", layer="gold") == gold > 0
    assert value(samples, "ragforge_stored_records", kind="chunks") == chunks > 0
    assert value(samples, "ragforge_stored_records", kind="vectors") == vectors > 0
    assert value(samples, "ragforge_storage_bytes", layer="vectors") == vectors * dimension * 4
    assert value(samples, "ragforge_stored_records", kind="chunk_sets") == 2
    assert value(samples, "ragforge_stored_records", kind="embedding_sets") == 2
    assert value(samples, "ragforge_stored_records", kind="lexical_index_sets") == 2
    for stage in ("chunking", "lexical_indexing", "embedding", "indexing"):
        assert (
            value(samples, "ragforge_pipeline_runs_finished_total", stage=stage, status="succeeded")
            == 2
        )
        assert value(samples, "ragforge_pipeline_open_failures", stage=stage) == 0

    # A new version leaves the old one's outputs behind: the document is pending again.
    upload(ingestion, "alpha.md", b"# Alpha\n\nA second version with new content.\n")
    assert backlog(scraper.scrape())["normalization"] == 1

    # A permanent failure: one failed run, one failed attempt, one open failure, no retry.
    gamma = upload(ingestion, "gamma.md", b"# Gamma\n\nReconciliation compares stores.\n")
    with (
        patch.object(normalization, "_attempt", side_effect=ValueError("boom")),
        pytest.raises(ValueError, match="boom"),
    ):
        normalization.normalize(gamma.document_id)
    # A transient failure: the first attempt fails and the second succeeds.
    delta = upload(ingestion, "delta.md", b"# Delta\n\nDeleted documents leave no vectors.\n")
    original = normalization.objects.get_object
    calls: list[Any] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        if len(calls) == 1:
            raise ProtocolError("connection reset by peer")
        return original(*args, **kwargs)

    with patch.object(normalization.objects, "get_object", side_effect=flaky):
        assert normalization.normalize(delta.document_id).attempts == 2

    # One stalled run (two hours old) and one fresh running run.
    with database.begin() as connection:
        for stage, age in (("embedding", "2 hours"), ("chunking", "1 minute")):
            connection.execute(
                text(
                    "INSERT INTO pipeline_runs (run_id, correlation_id, status, stage, started_at)"
                    " VALUES (:run, :run, 'running', :stage, now() - CAST(:age AS interval))"
                ),
                {"run": uuid4(), "stage": stage, "age": age},
            )
    samples = scraper.scrape()
    normalization_runs = lambda status: value(  # noqa: E731
        samples, "ragforge_pipeline_runs_finished_total", stage="normalization", status=status
    )
    assert (normalization_runs("succeeded"), normalization_runs("failed")) == (4, 1)
    attempts = lambda status: value(  # noqa: E731
        samples, "ragforge_stage_attempts_finished_total", stage="normalization", status=status
    )
    assert (attempts("succeeded"), attempts("failed")) == (4, 2)
    assert value(samples, "ragforge_stage_attempt_retries_total", stage="normalization") == 1
    assert value(samples, "ragforge_stage_attempt_retries_total", stage="ingestion") == 0
    assert value(samples, "ragforge_pipeline_open_failures", stage="normalization") == 1
    assert value(samples, "ragforge_pipeline_open_failures", stage="embedding") == 0
    assert value(samples, "ragforge_pipeline_runs_running", stage="embedding") == 1
    assert value(samples, "ragforge_pipeline_runs_stalled", stage="embedding") == 1
    assert (
        7200 <= value(samples, "ragforge_pipeline_oldest_running_seconds", stage="embedding") < 7300
    )
    assert value(samples, "ragforge_pipeline_runs_running", stage="chunking") == 1
    assert value(samples, "ragforge_pipeline_runs_stalled", stage="chunking") == 0
    assert 60 <= value(samples, "ragforge_pipeline_oldest_running_seconds", stage="chunking") < 160
    assert value(samples, "ragforge_pipeline_runs_stalled", stage="normalization") == 0
    # alpha's second version and gamma are pending; delta and the stalled rows are not.
    assert backlog(samples)["normalization"] == 2

    # The collector's open-failure rule is RunHistory's.
    failures = RunHistory(database).failures()
    assert [f.stage for f in failures] == ["normalization"]

    # Reprocessing the failed input resolves it; the run history keeps its failures.
    normalization.normalize(gamma.document_id)
    samples = scraper.scrape()
    assert value(samples, "ragforge_pipeline_open_failures", stage="normalization") == 0
    assert RunHistory(database).failures() == []
    assert (
        value(
            samples, "ragforge_pipeline_runs_finished_total", stage="normalization", status="failed"
        )
        == 1
    )
    assert backlog(samples)["normalization"] == 1

    ingestion.delete_document(beta.document_id)
    samples = scraper.scrape()
    assert value(samples, "ragforge_documents", lifecycle_state="deleted") == 1
    assert value(samples, "ragforge_documents", lifecycle_state="active") == 4
    unregister_state_metrics(scraper.registry)


def test_every_exposed_sample_is_a_documented_metric(
    scraper: Scraper, ingestion: IngestionService
) -> None:
    upload(ingestion, "one.txt", b"plain text document")
    names = {name for name, _ in scraper.scrape()}
    assert names <= set(STATE_METRICS)
    assert {"ragforge_state_scrape_success", "ragforge_backlog_documents"} <= names
