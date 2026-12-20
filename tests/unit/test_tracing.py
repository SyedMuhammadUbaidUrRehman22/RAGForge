"""Correlation IDs as trace IDs, span error status, and trace context in logs."""

from uuid import uuid4

import pytest
import structlog
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from ragforge.observability import configure_logging
from ragforge.observability.tracing import (
    CORRELATION_ATTRIBUTE,
    correlation_scope,
    current_correlation,
    span,
    trace_id_of,
)


def test_root_span_in_a_correlation_scope_uses_the_correlation_as_trace_id(
    spans: InMemorySpanExporter,
) -> None:
    correlation = uuid4()
    with correlation_scope(correlation), span("test.parent"), span("test.child", {"n": 1}):
        assert current_correlation() == correlation
    assert current_correlation() is None

    finished = {item.name: item for item in spans.get_finished_spans()}
    parent, child = finished["test.parent"], finished["test.child"]
    assert parent.context is not None and child.context is not None
    assert format(parent.context.trace_id, "032x") == trace_id_of(correlation)
    assert child.context.trace_id == parent.context.trace_id
    assert child.parent is not None and child.parent.span_id == parent.context.span_id
    assert child.attributes is not None and child.attributes[CORRELATION_ATTRIBUTE] == str(
        correlation
    )


def test_roots_outside_a_scope_get_random_trace_ids(spans: InMemorySpanExporter) -> None:
    with span("test.one"):
        pass
    with span("test.two"):
        pass
    one, two = spans.get_finished_spans()
    assert one.context is not None and two.context is not None
    assert one.context.trace_id != two.context.trace_id
    assert one.attributes is not None and CORRELATION_ATTRIBUTE not in one.attributes


def test_an_escaping_exception_marks_the_span_failed(spans: InMemorySpanExporter) -> None:
    with pytest.raises(RuntimeError), span("test.failing"):
        raise RuntimeError("boom")
    (failed,) = spans.get_finished_spans()
    assert failed.status.status_code is StatusCode.ERROR
    assert [event.name for event in failed.events] == ["exception"]


def test_logs_carry_the_trace_and_correlation_ids(
    spans: InMemorySpanExporter, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging("INFO")
    correlation = uuid4()
    with correlation_scope(correlation), span("test.logged"):
        structlog.get_logger().info("traced_event")
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert f'"trace_id": "{trace_id_of(correlation)}"' in line
    assert f'"correlation_id": "{correlation}"' in line


def test_failed_spans_keep_the_error_type_but_not_its_message(
    spans: InMemorySpanExporter,
) -> None:
    with pytest.raises(ConnectionError), span("test.secret"):
        raise ConnectionError("postgresql://user:hunter2@db/ragforge refused")
    (failed,) = spans.get_finished_spans()
    (event,) = failed.events
    assert event.attributes == {"exception.type": "ConnectionError"}
    assert "hunter2" not in str(failed.status.description)
