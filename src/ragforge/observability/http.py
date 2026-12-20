"""Correlation IDs, server spans, and request metrics for the HTTP API.

`CorrelationMiddleware` is a pure ASGI middleware that wraps the whole application,
outside Starlette's own error handling, so every response carries `X-Correlation-ID`,
including 422s and unhandled 500s. It gives each request one correlation ID (the
caller's header or a fresh UUID), opens a SERVER span whose trace ID is that
correlation (unless the caller sent a W3C `traceparent`, which stays the parent), and
records the request metrics under the route template. Scrapes of `/metrics` and
probes of `/health` are counted but not traced: their spans, and the SQL spans of the
state collector under them, would be most of the traces a quiet deployment records.
"""

import json
from collections.abc import MutableMapping
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.propagate import extract
from opentelemetry.trace import (
    NonRecordingSpan,
    SpanContext,
    SpanKind,
    Status,
    StatusCode,
    TraceFlags,
)
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ragforge.observability import HTTP_IN_PROGRESS, record_http
from ragforge.observability.tracing import CORRELATION_HEADER, correlation_scope, span

UNMATCHED_ROUTE = "unmatched"
OTHER_METHOD = "_OTHER"
KNOWN_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"})
UNTRACED_PATHS = frozenset({"/metrics", "/health"})
_HEADER = CORRELATION_HEADER.lower().encode("latin-1")
_Headers = list[tuple[bytes, bytes]]


class CorrelationMiddleware:
    """Pure ASGI middleware; add it outermost (see `ObservedFastAPI`)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers: _Headers = list(scope.get("headers", ()))
        method = _method_of(scope)
        supplied = next((value for key, value in headers if key == _HEADER), None)
        try:
            correlation = uuid4() if supplied is None else UUID(supplied.decode("latin-1").strip())
        except ValueError:
            await self._reject(send, method)
            return
        # Endpoints read the ID through their `x_correlation_id` Header parameter, so
        # the request they see always carries the canonical ID this request is traced by.
        scope["headers"] = [
            *(item for item in headers if item[0] != _HEADER),
            (_HEADER, str(correlation).encode("ascii")),
        ]
        await self._serve(scope, receive, send, method, correlation)

    async def _serve(
        self, scope: Scope, receive: Receive, send: Send, method: str, correlation: UUID
    ) -> None:
        status_code: int | None = None

        async def send_with_correlation(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                message["headers"] = _with_header(message.get("headers", ()), correlation)
            await send(message)

        started = perf_counter()
        HTTP_IN_PROGRESS.labels(method=method).inc()
        carrier = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope["headers"]
        }
        untraced = scope.get("path") in UNTRACED_PATHS
        token = otel_context.attach(_unsampled() if untraced else extract(carrier))
        try:
            with (
                correlation_scope(correlation),
                span(
                    method,
                    {"http.request.method": method, "url.path": scope.get("path", "")},
                    kind=SpanKind.SERVER,
                ) as current,
            ):
                try:
                    await self.app(scope, receive, send_with_correlation)
                finally:
                    route = _route_of(scope)
                    final = status_code if status_code is not None else 500
                    if route != UNMATCHED_ROUTE:
                        current.set_attribute("http.route", route)
                    current.set_attribute("http.response.status_code", final)
                    current.update_name(f"{method} {route}")
                    if final >= 500:
                        # No message: exception text may hold credentials or document text.
                        current.set_status(Status(StatusCode.ERROR))
                    record_http(method, route, final, perf_counter() - started)
        finally:
            otel_context.detach(token)
            HTTP_IN_PROGRESS.labels(method=method).dec()

    async def _reject(self, send: Send, method: str) -> None:
        """Answer 422 for a header that is not a UUID; the response carries a fresh ID."""

        started = perf_counter()
        body = json.dumps({"detail": f"{CORRELATION_HEADER} must be a UUID"}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 422,
                "headers": _with_header(
                    [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                    uuid4(),
                ),
            }
        )
        await send({"type": "http.response.body", "body": body})
        record_http(method, UNMATCHED_ROUTE, 422, perf_counter() - started)


class ObservedFastAPI(FastAPI):
    """FastAPI with `CorrelationMiddleware` outside every other middleware and handler."""

    def build_middleware_stack(self) -> ASGIApp:
        return CorrelationMiddleware(super().build_middleware_stack())


def _unsampled() -> otel_context.Context:
    """A context whose current span is unsampled, so spans started under it are dropped."""

    parent = SpanContext(
        trace_id=uuid4().int,
        span_id=uuid4().int >> 64,
        is_remote=True,
        trace_flags=TraceFlags(TraceFlags.DEFAULT),
    )
    return trace.set_span_in_context(NonRecordingSpan(parent))


def _method_of(scope: Scope) -> str:
    method = str(scope.get("method", "")).upper()
    return method if method in KNOWN_METHODS else OTHER_METHOD


def _route_of(scope: MutableMapping[str, Any]) -> str:
    template = getattr(scope.get("route"), "path", None)
    return template if isinstance(template, str) and template else UNMATCHED_ROUTE


def _with_header(headers: Any, correlation: UUID) -> _Headers:
    kept = [(bytes(key), bytes(value)) for key, value in headers if bytes(key).lower() != _HEADER]
    kept.append((_HEADER, str(correlation).encode("ascii")))
    return kept


__all__ = ["CorrelationMiddleware", "ObservedFastAPI"]
