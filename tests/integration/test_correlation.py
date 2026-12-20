"""M7 acceptance: one correlation ID traces an API request through every stage and job."""

from io import BytesIO
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy import Engine, text

from ragforge.api.app import create_app
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.observability.tracing import CORRELATION_HEADER, CORRELATION_TAG
from ragforge.orchestration.pipeline import Services
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalService

pytestmark = pytest.mark.integration

BODY = b"# Tracing\n\nOne correlation identifier names every span of a request.\n"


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


def traces(spans: InMemorySpanExporter) -> set[str]:
    return {
        format(item.context.trace_id, "032x")
        for item in spans.get_finished_spans()
        if item.context is not None
    }


def correlations(engine: Engine, document: UUID, *, stage_not: str | None = None) -> set[UUID]:
    with engine.connect() as connection:
        return set(
            connection.scalars(
                text(
                    "SELECT DISTINCT correlation_id FROM pipeline_runs WHERE document_id = :id "
                    "AND (CAST(:skip AS text) IS NULL OR stage <> :skip)"
                ),
                {"id": document, "skip": stage_not},
            )
        )


def ingest_through_api(services: Services, correlation: UUID, spans: InMemorySpanExporter) -> UUID:
    retrieval = RetrievalService(
        services.engine, services.indexing.client, services.indexing.settings
    )
    app = create_app(
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )
    headers = {CORRELATION_HEADER: str(correlation)}
    with TestClient(app) as client:
        spans.clear()
        uploaded = client.post(
            "/documents", files={"file": ("tracing.md", BODY, "text/markdown")}, headers=headers
        )
        assert uploaded.status_code == 200, uploaded.text
        assert uploaded.headers[CORRELATION_HEADER] == str(correlation)
        assert uploaded.json()["correlation_id"] == str(correlation)
        document = UUID(uploaded.json()["document_id"])
        piped = client.post(f"/documents/{document}/pipeline", headers=headers)
        assert piped.status_code == 200, piped.text
        assert piped.headers[CORRELATION_HEADER] == str(correlation)
    return document


def test_one_correlation_id_traces_an_api_request_through_every_stage(
    services: Services, spans: InMemorySpanExporter
) -> None:
    correlation = uuid4()
    document = ingest_through_api(services, correlation, spans)

    finished = spans.get_finished_spans()
    assert traces(spans) == {correlation.hex}
    names = {item.name for item in finished}
    assert {"POST /documents", "POST /documents/{document_id}/pipeline"} <= names
    assert any(name.startswith("stage.") for name in names), names
    server = [item for item in finished if item.name.startswith("POST ")]
    assert len(server) == 2 and all(item.parent is None for item in server)

    assert correlations(services.engine, document) == {correlation}
    with services.engine.connect() as connection:
        stages = set(
            connection.scalars(
                text("SELECT stage FROM pipeline_runs WHERE document_id = :id"), {"id": document}
            )
        )
    assert {"ingestion", "normalization", "chunking", "embedding", "indexing"} <= stages


def test_dagster_continues_the_trace_of_the_request_that_ingested_the_document(
    services: Services, spans: InMemorySpanExporter
) -> None:
    dg = pytest.importorskip("dagster")
    from ragforge.orchestration import definitions

    correlation = uuid4()
    document = ingest_through_api(services, correlation, spans)

    instance = dg.DagsterInstance.ephemeral()
    platform = definitions.Platform(services, services.indexing.settings)
    tick = definitions.document_sensor(
        dg.build_sensor_context(instance=instance, resources={definitions.RESOURCE: platform})
    )
    [request] = tick.run_requests
    assert request.partition_key == str(document)
    assert request.tags[CORRELATION_TAG] == str(correlation)

    # The API pipeline already checkpointed the first version, so Dagster would have nothing
    # to do for it: a second version has its own ingestion run, correlation, and sensor tag.
    newer = uuid4()
    changed = services.ingestion.ingest(
        BytesIO(BODY + b"\nA second version.\n"),
        "upload",
        "upload://local/tracing.md",
        "tracing.md",
        newer,
    )
    assert changed.document_id == document and changed.outcome == "created"
    second = definitions.document_sensor(
        dg.build_sensor_context(
            instance=instance, resources={definitions.RESOURCE: platform}, cursor=tick.cursor
        )
    )
    [follow_up] = second.run_requests
    assert follow_up.tags[CORRELATION_TAG] == str(newer)

    instance.add_dynamic_partitions("documents", [str(document)])
    assets = definitions.document_assets(None)
    processing = [key for key in definitions.ASSET_STAGES if key != "bronze_document"]
    with services.engine.connect() as connection:
        before = set(connection.scalars(text("SELECT run_id FROM pipeline_runs")))
    spans.clear()
    result: Any = dg.materialize(
        assets,
        selection=processing,
        partition_key=str(document),
        instance=instance,
        resources={definitions.RESOURCE: platform},
        tags=dict(follow_up.tags),
    )
    assert result.success
    assert traces(spans) == {newer.hex}
    steps = [item for item in spans.get_finished_spans() if item.name == "dagster.step"]
    assert {item.attributes["dagster.asset"] for item in steps if item.attributes} == set(
        processing
    )
    assert all(
        item.attributes and item.attributes["dagster.run_id"] == result.run_id for item in steps
    )
    with services.engine.connect() as connection:
        created = list(
            connection.execute(
                text("SELECT correlation_id FROM pipeline_runs WHERE NOT run_id = ANY(:old)"),
                {"old": list(before)},
            ).scalars()
        )
    assert created and set(created) == {newer}
