"""Structured logging, request context, and the catalog of in-process metrics.

Every Prometheus metric a RAGForge process exports is defined here or, for
metrics derived from PostgreSQL at scrape time, in `observability.state`.
Dashboards and alert rules in `infrastructure/` may reference only these names.
"""

import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import structlog
from opentelemetry.trace import Span
from opentelemetry.util.types import AttributeValue
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from structlog.contextvars import bind_contextvars, clear_contextvars, merge_contextvars

from ragforge import __version__
from ragforge.observability.tracing import add_trace_context, span

BUILD_INFO = Gauge(
    "ragforge_build_info", "Always 1; labelled with the RAGForge version", ("version",)
)
BUILD_INFO.labels(version=__version__).set(1)

HTTP_REQUESTS = Counter(
    "ragforge_http_requests_total",
    "API requests by method, route template, and status code",
    ("method", "route", "status_code"),
)
HTTP_DURATION = Histogram(
    "ragforge_http_request_duration_seconds", "API request duration", ("method", "route")
)
HTTP_IN_PROGRESS = Gauge(
    "ragforge_http_requests_in_progress", "API requests being served", ("method",)
)

DB_QUERY_DURATION = Histogram(
    "ragforge_db_query_duration_seconds",
    "SQL statement duration, by leading keyword (select, insert, update, delete, other)",
    ("operation",),
)
DB_QUERY_ERRORS = Counter(
    "ragforge_db_query_errors_total", "SQL statements that raised", ("operation",)
)

OBJECT_OPERATIONS = Counter(
    "ragforge_object_operations_total",
    "Object-storage operations by outcome (ok, error)",
    ("operation", "outcome"),
)
OBJECT_DURATION = Histogram(
    "ragforge_object_operation_duration_seconds",
    "Object-storage operation duration",
    ("operation",),
)
OBJECT_BYTES = Counter(
    "ragforge_object_bytes_total",
    "Bytes moved to or from object storage, by direction (written, read)",
    ("direction",),
)

VECTOR_OPERATIONS = Counter(
    "ragforge_vector_operations_total",
    "Vector-index (Qdrant) operations by outcome (ok, error)",
    ("operation", "outcome"),
)
VECTOR_DURATION = Histogram(
    "ragforge_vector_operation_duration_seconds", "Vector-index operation duration", ("operation",)
)

LAKEHOUSE_OPERATIONS = Counter(
    "ragforge_lakehouse_operations_total",
    "Iceberg table operations by outcome (ok, error)",
    ("operation", "outcome"),
)
LAKEHOUSE_DURATION = Histogram(
    "ragforge_lakehouse_operation_duration_seconds",
    "Iceberg table operation duration",
    ("operation",),
)

MODEL_CALLS = Counter(
    "ragforge_model_calls_total",
    "Model calls by kind (embed_documents, embed_query, rerank) and outcome (ok, error)",
    ("model", "kind", "outcome"),
)
MODEL_DURATION = Histogram(
    "ragforge_model_call_duration_seconds", "Model call duration", ("model", "kind")
)
MODEL_INPUTS = Counter("ragforge_model_inputs_total", "Texts sent to models", ("model", "kind"))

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
            add_trace_context,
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


def record_http(method: str, route: str, status_code: int, duration_seconds: float) -> None:
    """Record one served request; `route` is the route template, never the raw path."""

    HTTP_REQUESTS.labels(method=method, route=route, status_code=str(status_code)).inc()
    HTTP_DURATION.labels(method=method, route=route).observe(duration_seconds)


Tolerate = Callable[[Exception], bool]
"""Says whether an exception is an expected answer (e.g. "object not found"), not a failure."""


@contextmanager
def _observed(
    name: str,
    attributes: Mapping[str, AttributeValue],
    record: Callable[[str, float], None],
    tolerate: Tolerate | None,
) -> Iterator[Span]:
    """Open span `name`, then call `record(outcome, seconds)` however the block ends.

    An exception that `tolerate` accepts leaves the span and metric successful but is
    still raised to the caller. Any other exception marks the span failed.
    """

    started = perf_counter()
    outcome = "ok"
    tolerated: Exception | None = None
    try:
        with span(name, attributes) as current:
            try:
                yield current
            except Exception as error:
                if tolerate is None or not tolerate(error):
                    raise
                current.set_attribute("ragforge.expected_error", type(error).__name__)
                tolerated = error
    except BaseException:
        outcome = "error"
        raise
    finally:
        record(outcome, perf_counter() - started)
    if tolerated is not None:
        raise tolerated


class ObjectCall:
    """The span of one object-storage call, to which the caller reports bytes moved."""

    def __init__(self, current: Span) -> None:
        self.span = current

    def add_bytes(self, direction: Literal["written", "read"], count: int) -> None:
        OBJECT_BYTES.labels(direction=direction).inc(count)
        self.span.set_attribute(f"ragforge.bytes_{direction}", count)


@contextmanager
def observe_object(
    operation: str, bucket: str, *, tolerate: Tolerate | None = None
) -> Iterator[ObjectCall]:
    """Span `object.<operation>` plus object-storage metrics around one call.

    `operation` is a bounded name (put, get, stat, remove, bucket_exists, make_bucket, ...).
    Errors are re-raised unchanged after the metric and span record them.
    """

    def record(outcome: str, seconds: float) -> None:
        OBJECT_OPERATIONS.labels(operation=operation, outcome=outcome).inc()
        OBJECT_DURATION.labels(operation=operation).observe(seconds)

    with _observed(f"object.{operation}", {"ragforge.bucket": bucket}, record, tolerate) as current:
        yield ObjectCall(current)


@contextmanager
def observe_vector(
    operation: str, collection: str, *, tolerate: Tolerate | None = None
) -> Iterator[Span]:
    """Span `vector.<operation>` plus vector-index metrics around one Qdrant call."""

    def record(outcome: str, seconds: float) -> None:
        VECTOR_OPERATIONS.labels(operation=operation, outcome=outcome).inc()
        VECTOR_DURATION.labels(operation=operation).observe(seconds)

    with _observed(
        f"vector.{operation}", {"ragforge.collection": collection}, record, tolerate
    ) as current:
        yield current


@contextmanager
def observe_lakehouse(operation: str, table: str) -> Iterator[Span]:
    """Span `lakehouse.<operation>` plus metrics around one Iceberg table operation.

    `operation` is a bounded name (load, create, append, replace, evolve, scan, ...).
    """

    def record(outcome: str, seconds: float) -> None:
        LAKEHOUSE_OPERATIONS.labels(operation=operation, outcome=outcome).inc()
        LAKEHOUSE_DURATION.labels(operation=operation).observe(seconds)

    with _observed(f"lakehouse.{operation}", {"ragforge.table": table}, record, None) as current:
        yield current


ModelKind = Literal["embed_documents", "embed_query", "rerank"]


@contextmanager
def observe_model(model: str, kind: ModelKind, inputs: int) -> Iterator[Span]:
    """Span `model.<kind>` plus model-call metrics around one call over `inputs` texts.

    `model` is the registry selector (`hashing@1`), never a free-form string.
    """

    def record(outcome: str, seconds: float) -> None:
        MODEL_CALLS.labels(model=model, kind=kind, outcome=outcome).inc()
        MODEL_DURATION.labels(model=model, kind=kind).observe(seconds)
        MODEL_INPUTS.labels(model=model, kind=kind).inc(inputs)

    attributes: dict[str, AttributeValue] = {"ragforge.model": model, "ragforge.inputs": inputs}
    with _observed(f"model.{kind}", attributes, record, None) as current:
        yield current


def metrics_response() -> tuple[bytes, str]:
    """Return the Prometheus exposition body and content type."""

    return generate_latest(), CONTENT_TYPE_LATEST
