"""Correlation header, server span, and request metrics of the HTTP middleware."""

from typing import Annotated
from uuid import UUID, uuid4

import pytest
from fastapi import Header
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from prometheus_client import REGISTRY

from ragforge.observability.http import ObservedFastAPI
from ragforge.observability.tracing import CORRELATION_ATTRIBUTE, CORRELATION_HEADER, span


def make_app() -> ObservedFastAPI:
    app = ObservedFastAPI()

    @app.get("/items/{item_id}")
    def item(
        item_id: int, x_correlation_id: Annotated[UUID | None, Header()] = None
    ) -> dict[str, str | None]:
        return {"seen": str(x_correlation_id) if x_correlation_id else None}

    @app.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret connection string")

    @app.get("/unavailable")
    def unavailable() -> None:
        from fastapi import HTTPException

        raise HTTPException(status_code=503, detail="Storage unavailable")

    return app


@pytest.fixture
def client() -> TestClient:
    return TestClient(make_app(), raise_server_exceptions=False)


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_a_missing_header_is_generated_echoed_and_seen_by_the_endpoint(
    client: TestClient,
) -> None:
    response = client.get("/items/1")
    echoed = UUID(response.headers[CORRELATION_HEADER])
    assert response.json() == {"seen": str(echoed)}


def test_a_supplied_header_is_echoed_and_seen_by_the_endpoint(client: TestClient) -> None:
    correlation = uuid4()
    response = client.get("/items/1", headers={CORRELATION_HEADER: str(correlation).upper()})
    assert response.headers[CORRELATION_HEADER] == str(correlation)
    assert response.json() == {"seen": str(correlation)}


def test_an_invalid_header_is_a_422_that_still_carries_a_correlation_id(
    client: TestClient,
) -> None:
    response = client.get("/items/1", headers={CORRELATION_HEADER: "not-a-uuid"})
    assert response.status_code == 422
    assert "UUID" in response.json()["detail"]
    UUID(response.headers[CORRELATION_HEADER])


def test_errors_and_unknown_routes_carry_the_header_too(client: TestClient) -> None:
    for path, status in (("/missing", 404), ("/unavailable", 503), ("/boom", 500)):
        response = client.get(path)
        assert response.status_code == status
        UUID(response.headers[CORRELATION_HEADER])
    assert client.get("/items/x").status_code == 422
    assert CORRELATION_HEADER in client.get("/items/x").headers


def test_the_server_span_uses_the_correlation_as_its_trace_id(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    correlation = uuid4()
    client.get("/items/7", headers={CORRELATION_HEADER: str(correlation)})
    (server,) = spans.get_finished_spans()
    assert server.context is not None
    assert format(server.context.trace_id, "032x") == correlation.hex
    assert server.kind is SpanKind.SERVER
    assert server.name == "GET /items/{item_id}"
    assert server.attributes is not None
    assert server.attributes["http.request.method"] == "GET"
    assert server.attributes["http.route"] == "/items/{item_id}"
    assert server.attributes["url.path"] == "/items/7"
    assert server.attributes["http.response.status_code"] == 200
    assert server.attributes[CORRELATION_ATTRIBUTE] == str(correlation)
    assert server.status.status_code is StatusCode.UNSET


def test_a_generated_correlation_is_also_the_trace_id(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    response = client.get("/items/1")
    (server,) = spans.get_finished_spans()
    assert server.context is not None
    assert format(server.context.trace_id, "032x") == UUID(response.headers[CORRELATION_HEADER]).hex


def test_an_incoming_traceparent_is_the_parent(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    correlation, trace_id, parent = uuid4(), "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
    client.get(
        "/items/1",
        headers={
            CORRELATION_HEADER: str(correlation),
            "traceparent": f"00-{trace_id}-{parent}-01",
        },
    )
    (server,) = spans.get_finished_spans()
    assert server.context is not None and server.parent is not None
    assert format(server.context.trace_id, "032x") == trace_id
    assert format(server.parent.span_id, "016x") == parent
    assert server.attributes is not None
    assert server.attributes[CORRELATION_ATTRIBUTE] == str(correlation)


def test_metrics_use_the_route_template_not_the_raw_path(client: TestClient) -> None:
    labels = {"method": "GET", "route": "/items/{item_id}", "status_code": "200"}
    before = sample("ragforge_http_requests_total", **labels)
    unmatched = {"method": "GET", "route": "unmatched", "status_code": "404"}
    missing_before = sample("ragforge_http_requests_total", **unmatched)
    for item in (11, 22, 33):
        client.get(f"/items/{item}")
    client.get(f"/nothing/{uuid4()}")
    assert sample("ragforge_http_requests_total", **labels) == before + 3
    assert sample("ragforge_http_requests_total", **unmatched) == missing_before + 1
    assert (
        sample(
            "ragforge_http_request_duration_seconds_count",
            method="GET",
            route="/items/{item_id}",
        )
        >= 3
    )
    assert REGISTRY.get_sample_value("ragforge_http_requests_in_progress", {"method": "GET"}) == 0


def test_unusual_methods_share_one_label(client: TestClient) -> None:
    before = sample(
        "ragforge_http_requests_total", method="_OTHER", route="unmatched", status_code="405"
    )
    client.request("BREW", "/items/1")
    after = sum(
        s.value
        for family in REGISTRY.collect()
        if family.name == "ragforge_http_requests"
        for s in family.samples
        if s.labels.get("method") == "_OTHER"
    )
    assert after >= before + 1


def test_a_5xx_marks_the_span_failed_without_the_exception_message(
    client: TestClient, spans: InMemorySpanExporter
) -> None:
    client.get("/boom")
    client.get("/unavailable")
    boom, unavailable = sorted(spans.get_finished_spans(), key=lambda item: item.name)
    assert (boom.name, unavailable.name) == ("GET /boom", "GET /unavailable")
    for failed in (boom, unavailable):
        assert failed.status.status_code is StatusCode.ERROR
        assert failed.attributes is not None
        assert failed.attributes["http.response.status_code"] >= 500  # type: ignore[operator]
        assert "secret" not in repr(failed.status.description)
        for event in failed.events:
            assert "secret" not in repr(event.attributes)
    assert [event.name for event in boom.events] == ["exception"]
    assert boom.events[0].attributes is not None
    assert boom.events[0].attributes["exception.type"] == "RuntimeError"


def test_metrics_scrapes_are_counted_but_not_traced(spans: InMemorySpanExporter) -> None:
    app = ObservedFastAPI()

    @app.get("/metrics")
    def metrics() -> dict[str, str]:
        with span("test.inside_scrape"):
            return {}

    before = (
        REGISTRY.get_sample_value(
            "ragforge_http_requests_total",
            {"method": "GET", "route": "/metrics", "status_code": "200"},
        )
        or 0.0
    )
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == 200 and CORRELATION_HEADER in response.headers
    assert spans.get_finished_spans() == ()
    after = REGISTRY.get_sample_value(
        "ragforge_http_requests_total",
        {"method": "GET", "route": "/metrics", "status_code": "200"},
    )
    assert after == before + 1
