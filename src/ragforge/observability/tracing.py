"""OpenTelemetry tracing in which a correlation ID is a trace ID.

RAGForge gives every unit of work a correlation ID: an API request, a CLI command,
a Dagster run. While a correlation scope is active, every new root span takes the
correlation UUID's 128 bits as its trace ID, so one correlation ID names one trace
in every process that works on it. No context has to travel between the API, the
CLI, and Dagster step processes for their spans to join the same trace.

An incoming W3C `traceparent` still wins: a span with a valid parent keeps its
parent's trace, and the correlation ID stays on every span as the
`ragforge.correlation_id` attribute.

Spans are recorded only after `configure_tracing` installs the SDK provider. Until
then the API's default no-op provider makes every `span(...)` nearly free, so
domain code may open spans unconditionally.
"""

from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from uuid import UUID

import structlog
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from ragforge import __version__
from ragforge.config import Settings

TRACER_NAME = "ragforge"
CORRELATION_HEADER = "X-Correlation-ID"
"""Request and response header carrying the correlation ID of an API request."""
CORRELATION_TAG = "ragforge/correlation_id"
"""Dagster run tag naming the correlation ID a run continues; a run without it uses its run ID."""
CORRELATION_ATTRIBUTE = "ragforge.correlation_id"
"""Span attribute set on every span opened with `span(...)` inside a correlation scope."""

_CORRELATION: ContextVar[UUID | None] = ContextVar("ragforge_correlation", default=None)
_PROVIDER: TracerProvider | None = None
logger = structlog.get_logger()


class CorrelationIdGenerator(RandomIdGenerator):
    """Root spans started inside a correlation scope use the correlation ID as trace ID."""

    def generate_trace_id(self) -> int:
        correlation = _CORRELATION.get()
        if correlation is not None and correlation.int:
            return correlation.int
        return super().generate_trace_id()


def trace_id_of(correlation: UUID) -> str:
    """The trace ID, as tracing backends display it, of a correlation ID's root spans."""

    return correlation.hex


def current_correlation() -> UUID | None:
    return _CORRELATION.get()


@contextmanager
def correlation_scope(correlation: UUID) -> Iterator[UUID]:
    """Make `correlation` the trace ID of new root spans and the logs' `correlation_id`."""

    token = _CORRELATION.set(correlation)
    try:
        with structlog.contextvars.bound_contextvars(correlation_id=str(correlation)):
            yield correlation
    finally:
        _CORRELATION.reset(token)


def tracer() -> trace.Tracer:
    return trace.get_tracer(TRACER_NAME, __version__)


@contextmanager
def span(
    name: str,
    attributes: Mapping[str, AttributeValue] | None = None,
    *,
    kind: SpanKind = SpanKind.INTERNAL,
    failure_message: Callable[[BaseException], str | None] | None = None,
) -> Iterator[Span]:
    """Open a current span. An exception escaping it marks the span failed (`mark_failed`).

    Name spans `<component>.<operation>` with low cardinality (`stage.normalization`,
    `object.put`); put identifiers in attributes, never in the name.

    `failure_message` maps an escaping exception to a message that is safe to keep on
    the span (see `mark_failed`); without it only the error type is recorded.
    """

    merged: dict[str, AttributeValue] = dict(attributes or {})
    if (correlation := _CORRELATION.get()) is not None:
        merged[CORRELATION_ATTRIBUTE] = str(correlation)
    with tracer().start_as_current_span(
        name,
        kind=kind,
        attributes=merged,
        record_exception=False,
        set_status_on_exception=False,
    ) as current:
        try:
            yield current
        except Exception as error:
            mark_failed(current, error, failure_message(error) if failure_message else None)
            raise


def mark_failed(current: Span, error: BaseException, message: str | None = None) -> None:
    """Set ERROR status and add an `exception` event that names the error type.

    Exception messages may hold credentials, connection strings, or document text,
    so a span gets a message only when the caller passes one that is safe to keep,
    such as `processing.stage.persistable_message(...)`.
    """

    attributes: dict[str, AttributeValue] = {"exception.type": type(error).__qualname__}
    if message:
        attributes["exception.message"] = message
    current.add_event("exception", attributes)
    current.set_status(Status(StatusCode.ERROR, message or type(error).__name__))


def add_trace_context(
    logger: Any, method_name: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: add the current span's trace and span IDs to a log event."""

    context = trace.get_current_span().get_span_context()
    if context.is_valid:
        event_dict["trace_id"] = format(context.trace_id, "032x")
        event_dict["span_id"] = format(context.span_id, "016x")
    return event_dict


def configure_tracing(settings: Settings, *processors: SpanProcessor) -> TracerProvider:
    """Install the SDK tracer provider once per process; later calls only add `processors`.

    The first call's settings decide the resource, sampler, and exporter. Spans are
    exported over OTLP/HTTP to `settings.otlp_endpoint` when it is set (the exporter
    comes from the `observability` extra) and to any given processors, such as a
    test's in-memory exporter.
    """

    global _PROVIDER
    if _PROVIDER is None:
        provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": settings.service_name,
                    "service.version": __version__,
                    "deployment.environment": settings.environment,
                }
            ),
            sampler=ParentBased(TraceIdRatioBased(settings.trace_sample_ratio)),
            id_generator=CorrelationIdGenerator(),
        )
        if settings.otlp_endpoint and (exporter := _otlp_exporter(settings.otlp_endpoint)):
            provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _PROVIDER = provider
    for processor in processors:
        _PROVIDER.add_span_processor(processor)
    return _PROVIDER


def flush_tracing(timeout_millis: int = 5000) -> bool:
    """Export buffered spans now, e.g. before a short-lived process or step exits."""

    return _PROVIDER.force_flush(timeout_millis) if _PROVIDER is not None else True


def _otlp_exporter(endpoint: str) -> SpanExporter | None:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        logger.warning("otlp_exporter_unavailable", detail="install the observability extra")
        return None
    return OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")
