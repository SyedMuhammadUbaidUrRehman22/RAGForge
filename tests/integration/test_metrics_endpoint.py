"""M7 acceptance: a forced stage failure reaches the series that the alert rules read.

The promtool tests in `infrastructure/prometheus/tests` drive every alert with
synthetic series. This test closes the other half: a real failure, forced through
the API, appears on `GET /metrics` under the names and labels those rules match.
"""

from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from prometheus_client.parser import text_string_to_metric_families

from ragforge.api.app import create_app
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalService
from ragforge.storage.objects import split_uri

pytestmark = pytest.mark.integration

Samples = dict[tuple[str, frozenset[tuple[str, str]]], float]


@pytest.fixture
def app(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    lexical: LexicalIndexService,
    retrieval: RetrievalService,
) -> FastAPI:
    return create_app(ingestion, normalization, chunking, embedding, indexing, lexical, retrieval)


def scrape(client: TestClient) -> Samples:
    response = client.get("/metrics")
    assert response.status_code == 200
    return {
        (sample.name, frozenset(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    }


def value(samples: Samples, name: str, **labels: str) -> float:
    return samples.get((name, frozenset(labels.items())), 0.0)


def test_a_forced_normalization_failure_is_visible_to_the_alert_series(
    app: FastAPI, ingestion: IngestionService
) -> None:
    route = "/documents/{document_id}/reprocess"
    labels = {"method": "POST", "route": route, "status_code": "500"}
    requests_before = REGISTRY.get_sample_value("ragforge_http_requests_total", labels) or 0.0

    with TestClient(app) as client:
        uploaded = client.post(
            "/documents", files={"file": ("broken.md", b"# Broken\n\nBronze will vanish.\n")}
        )
        assert uploaded.status_code == 200, uploaded.text
        document = UUID(uploaded.json()["document_id"])
        (version,) = ingestion.versions(document)
        # Force a permanent failure: the immutable Bronze object disappears under the version.
        ingestion.objects.remove_object(*split_uri(version.storage_uri))

        correlation = uuid4()
        failed = client.post(
            f"/documents/{document}/reprocess", headers={"X-Correlation-ID": str(correlation)}
        )
        assert failed.status_code == 500
        assert failed.headers["X-Correlation-ID"] == str(correlation)

        # The first scrape of this app, so the collector's cache holds nothing older.
        after = scrape(client)
        runs = client.get("/pipeline/runs", params={"correlation_id": str(correlation)})

    finished = "ragforge_pipeline_runs_finished_total"
    assert value(after, "ragforge_state_scrape_success") == 1.0
    # RagforgePipelineStageFailureRatio reads finished runs by stage and status.
    assert value(after, finished, stage="normalization", status="failed") == 1.0
    assert value(after, finished, stage="ingestion", status="succeeded") == 1.0
    assert value(after, "ragforge_pipeline_open_failures", stage="normalization") == 1.0
    # RagforgePipelineBacklogNotDraining: the failed version is still waiting.
    assert value(after, "ragforge_backlog_documents", stage="normalization") == 1.0
    # RagforgeApiHighErrorRatio reads status codes by route template, not by raw path.
    assert value(after, "ragforge_http_requests_total", **labels) == requests_before + 1
    assert [(run["stage"], run["status"]) for run in runs.json()] == [("normalization", "failed")]
