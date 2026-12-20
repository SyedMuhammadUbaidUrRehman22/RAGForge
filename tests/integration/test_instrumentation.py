"""M7 acceptance: one correlation ID names one trace across every component and store."""

from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from minio.error import S3Error
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY
from sqlalchemy import text

from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.observability.database import instrument_engine
from ragforge.observability.tracing import correlation_scope, trace_id_of
from ragforge.orchestration.pipeline import DocumentPipeline, Services
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService

pytestmark = pytest.mark.integration

BODY = "# Telemetry\n\nOne correlation identifier traces a request through every stage.\n"


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def services(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    lexical: LexicalIndexService,
) -> Services:
    instrument_engine(ingestion.engine)
    return Services(ingestion, normalization, chunking, embedding, indexing, lexical)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "telemetry.md"
    path.write_text(BODY)
    return path


def test_one_correlation_id_is_the_trace_of_every_stage_and_store(
    spans: InMemorySpanExporter,
    services: Services,
    retrieval: RetrievalService,
    source: Path,
) -> None:
    correlation = uuid4()
    with correlation_scope(correlation):
        document = services.ingestion.ingest_file(source).document_id
        reports = DocumentPipeline(services).run(document)
        result = retrieval.retrieve(
            RetrievalRequest(
                query="correlation identifier", method="hybrid", reranker="proximity", limit=3
            )
        )

    assert result.hits
    assert result.correlation_id == correlation
    finished = spans.get_finished_spans()
    trace_ids = {format(item.context.trace_id, "032x") for item in finished}
    assert trace_ids == {trace_id_of(correlation)}

    names = {item.name for item in finished}
    for expected in (
        "pipeline.run",
        "stage.ingestion",
        "stage.normalization",
        "stage.chunking",
        "stage.lexical_indexing",
        "stage.embedding",
        "stage.indexing",
        "stage.attempt",
        "object.put",
        "object.get",
        "vector.upsert",
        "vector.query",
        "model.embed_documents",
        "model.embed_query",
        "model.rerank",
        "retrieval.retrieve",
        "retrieval.lexical",
        "retrieval.vector",
        "retrieval.fusion",
        "retrieval.rerank",
    ):
        assert expected in names, expected
    statements = [item for item in finished if (item.attributes or {}).get("db.system")]
    assert statements, "SQL statements are traced when the observability extra is installed"
    assert not [item for item in finished if item.status.status_code is StatusCode.ERROR]

    assert [report.stage for report in reports][0] == "ingestion"
    with services.engine.connect() as connection:
        correlations = set(
            connection.scalars(text("SELECT DISTINCT correlation_id FROM pipeline_runs"))
        )
    assert correlations == {correlation}


def test_a_resumed_pipeline_records_skipped_stages_as_events(
    spans: InMemorySpanExporter, services: Services, source: Path
) -> None:
    document = services.ingestion.ingest_file(source).document_id
    pipeline = DocumentPipeline(services)
    pipeline.run(document)
    spans.clear()

    pipeline.run(document, correlation_id=uuid4())

    (root,) = [item for item in spans.get_finished_spans() if item.name == "pipeline.run"]
    skipped = {
        (event.attributes or {}).get("ragforge.stage")
        for event in root.events
        if event.name == "stage_skipped"
    }
    assert {"normalization", "chunking", "embedding", "indexing"} <= skipped
    assert not [s for s in spans.get_finished_spans() if s.name == "stage.chunking"]


def test_a_storage_failure_fails_the_stage_span_and_both_metrics(
    spans: InMemorySpanExporter,
    services: Services,
    source: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = services.ingestion.ingest_file(source).document_id
    spans.clear()

    def denied(*args: Any, **kwargs: Any) -> Any:
        raise S3Error(None, "AccessDenied", "Access Denied.", "/", "req", "host")  # type: ignore[arg-type]

    monkeypatch.setattr(services.normalization.objects, "get_object", denied)
    object_errors = sample("ragforge_object_operations_total", operation="get", outcome="error")
    failed = sample("ragforge_stage_runs_total", stage="normalization", status="failed")
    correlation = uuid4()

    with pytest.raises(S3Error):
        services.normalization.normalize(document, correlation_id=correlation)

    assert (
        sample("ragforge_object_operations_total", operation="get", outcome="error")
        == object_errors + 1
    )
    assert sample("ragforge_stage_runs_total", stage="normalization", status="failed") == failed + 1
    finished = spans.get_finished_spans()
    (stage_span,) = [item for item in finished if item.name == "stage.normalization"]
    (get_span,) = [item for item in finished if item.name == "object.get"]
    assert stage_span.status.status_code is StatusCode.ERROR
    assert stage_span.status.description == "Normalization failed; inspect service logs."
    assert get_span.status.status_code is StatusCode.ERROR
    assert get_span.context.trace_id == stage_span.context.trace_id == correlation.int
    run = _failed_run(services, correlation)
    assert run is not None


def _failed_run(services: Services, correlation: UUID) -> Any:
    with services.engine.connect() as connection:
        return connection.execute(
            text(
                "SELECT run_id FROM pipeline_runs WHERE correlation_id = :c AND status = 'failed'"
            ),
            {"c": correlation},
        ).first()
