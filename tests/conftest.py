"""Fixtures shared by unit and integration tests."""

from collections.abc import Iterator

import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ragforge.config import Settings
from ragforge.observability.tracing import configure_tracing

_EXPORTER = InMemorySpanExporter()
_installed = False


@pytest.fixture
def spans() -> Iterator[InMemorySpanExporter]:
    """Spans finished during the test. The tracer provider is installed once per process."""

    global _installed
    if not _installed:
        configure_tracing(Settings(_env_file=None), SimpleSpanProcessor(_EXPORTER))
        _installed = True
    _EXPORTER.clear()
    yield _EXPORTER
    _EXPORTER.clear()
