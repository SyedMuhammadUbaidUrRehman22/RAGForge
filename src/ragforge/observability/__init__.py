"""Structured logging, request context, and baseline metrics."""

import logging
from uuid import UUID, uuid4

import structlog
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from structlog.contextvars import bind_contextvars, clear_contextvars, merge_contextvars

STAGE_RUNS = Counter("ragforge_stage_runs_total", "Pipeline stage executions", ("stage", "status"))
STAGE_DURATION = Histogram("ragforge_stage_duration_seconds", "Pipeline stage duration", ("stage",))
STAGE_RETRIES = Counter(
    "ragforge_stage_retries_total", "Transient stage failures that were retried", ("stage",)
)
QUARANTINED = Counter(
    "ragforge_quarantined_total", "New quarantine records by failed rule", ("stage", "rule")
)
CHUNKS_CREATED = Counter(
    "ragforge_chunks_created_total", "Chunks persisted in new chunk sets", ("chunker",)
)

EMBEDDINGS = Counter(
    "ragforge_embeddings_total",
    "Chunk vectors in new embedding sets, by whether they were generated or reused",
    ("model", "source"),
)
POINTS_INDEXED = Counter(
    "ragforge_vector_points_indexed_total", "Points written to the vector index", ("model",)
)

RECONCILIATION_FINDINGS = Counter(
    "ragforge_reconciliation_findings_total", "Divergences reconciliation found", ("kind",)
)
RECONCILIATION_REPAIRS = Counter(
    "ragforge_reconciliation_repairs_total",
    "Repairs reconciliation attempted, by outcome",
    ("kind", "result"),
)
ABANDONED_RUNS = Counter(
    "ragforge_abandoned_runs_total", "Runs reconciliation marked failed as abandoned", ("stage",)
)

RETRIEVALS = Counter(
    "ragforge_retrieval_requests_total", "Retrieval queries", ("method", "reranked")
)
RETRIEVAL_DURATION = Histogram(
    "ragforge_retrieval_duration_seconds", "Retrieval query duration", ("method",)
)


def configure_logging(level: str = "INFO") -> None:
    """Configure JSON logging once at process startup."""

    structlog.configure(
        processors=[
            merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level.upper())),
    )


def bind_run_context(
    correlation_id: UUID | None = None, run_id: UUID | None = None
) -> tuple[UUID, UUID]:
    """Create or bind IDs propagated across one pipeline run."""

    correlation_id = correlation_id or uuid4()
    run_id = run_id or uuid4()
    clear_contextvars()
    bind_contextvars(correlation_id=str(correlation_id), run_id=str(run_id))
    return correlation_id, run_id


def record_stage(stage: str, status: str, duration_seconds: float) -> None:
    """Record the minimum useful stage metrics."""

    STAGE_RUNS.labels(stage=stage, status=status).inc()
    STAGE_DURATION.labels(stage=stage).observe(duration_seconds)


def record_retry(stage: str) -> None:
    STAGE_RETRIES.labels(stage=stage).inc()


def record_quarantine(stage: str, rules: list[str]) -> None:
    for rule in sorted(set(rules)):
        QUARANTINED.labels(stage=stage, rule=rule).inc()


def record_chunks(chunker: str, count: int) -> None:
    CHUNKS_CREATED.labels(chunker=chunker).inc(count)


def record_embeddings(model: str, generated: int, reused: int) -> None:
    EMBEDDINGS.labels(model=model, source="generated").inc(generated)
    EMBEDDINGS.labels(model=model, source="reused").inc(reused)


def record_points(model: str, count: int) -> None:
    POINTS_INDEXED.labels(model=model).inc(count)


def record_finding(kind: str) -> None:
    RECONCILIATION_FINDINGS.labels(kind=kind).inc()


def record_repair(kind: str, repaired: bool) -> None:
    RECONCILIATION_REPAIRS.labels(kind=kind, result="repaired" if repaired else "failed").inc()


def record_abandoned(stage: str) -> None:
    ABANDONED_RUNS.labels(stage=stage).inc()


def record_retrieval(method: str, reranked: bool, duration_seconds: float) -> None:
    RETRIEVALS.labels(method=method, reranked=str(reranked).lower()).inc()
    RETRIEVAL_DURATION.labels(method=method).observe(duration_seconds)


def metrics_response() -> tuple[bytes, str]:
    """Return the Prometheus exposition body and content type."""

    return generate_latest(), CONTENT_TYPE_LATEST
