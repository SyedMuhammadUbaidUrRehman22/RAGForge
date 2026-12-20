"""Spans and metrics of stages, object storage, models, and SQL statements."""

from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from minio.error import S3Error
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from ragforge.config import Settings
from ragforge.embeddings.models import HashingEmbedder
from ragforge.observability import observe_model, observe_object, observe_vector
from ragforge.observability.database import classify, instrument_engine
from ragforge.observability.tracing import correlation_scope, trace_id_of
from ragforge.processing import stage as stage_module
from ragforge.processing.stage import persistable_message, run_stage
from ragforge.storage import database as database_module
from ragforge.storage.runs import RunSubject


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


class FakeEngine:
    @contextmanager
    def begin(self) -> Iterator[None]:
        yield None


@pytest.fixture(autouse=True)
def stub_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stage's run bookkeeping is SQL; these tests are about its spans."""

    def nothing(*args: Any, **kwargs: Any) -> None:
        return None

    stub = SimpleNamespace(
        start_run=nothing, start_attempt=nothing, finish_attempt=nothing, finish_run=nothing
    )
    monkeypatch.setattr(stage_module, "runs", stub)


def execute(
    attempt: Any, *, correlation: UUID | None = None, max_attempts: int = 3, stage: str = "chunking"
) -> Any:
    return run_stage(
        FakeEngine(),  # type: ignore[arg-type]
        stage,
        attempt,
        max_attempts=max_attempts,
        backoff_seconds=0,
        sleep=lambda _: None,
        correlation_id=correlation,
        subject=RunSubject("normalization", "input-1", uuid4()),
        context={},
    )


def by_name(spans: InMemorySpanExporter, name: str) -> list[Any]:
    return [item for item in spans.get_finished_spans() if item.name == name]


def test_a_successful_stage_is_one_trace_named_by_its_correlation(
    spans: InMemorySpanExporter,
) -> None:
    correlation = uuid4()
    result = execute(lambda run, attempt, started: "created", correlation=correlation)

    (stage_span,) = by_name(spans, "stage.chunking")
    (attempt_span,) = by_name(spans, "stage.attempt")
    assert stage_span.context.trace_id == attempt_span.context.trace_id
    assert format(stage_span.context.trace_id, "032x") == trace_id_of(correlation)
    assert attempt_span.parent.span_id == stage_span.context.span_id
    assert stage_span.status.status_code is not StatusCode.ERROR
    attributes = stage_span.attributes
    assert attributes["ragforge.stage"] == "chunking"
    assert attributes["ragforge.run_id"] == str(result.run_id)
    assert attributes["ragforge.input_type"] == "normalization"
    assert attributes["ragforge.input_id"] == "input-1"
    assert "ragforge.document_id" in attributes
    assert attributes["ragforge.outcome"] == "created"
    assert attributes["ragforge.attempts"] == 1
    assert attempt_span.attributes["ragforge.attempt_number"] == 1


def test_a_stage_inside_a_scope_uses_the_scope_as_its_correlation(
    spans: InMemorySpanExporter,
) -> None:
    correlation = uuid4()
    with correlation_scope(correlation):
        result = execute(lambda run, attempt, started: "unchanged")
    assert result.correlation_id == correlation
    (stage_span,) = by_name(spans, "stage.chunking")
    assert format(stage_span.context.trace_id, "032x") == trace_id_of(correlation)


def test_a_retried_attempt_fails_its_span_but_not_the_stage(spans: InMemorySpanExporter) -> None:
    calls = []

    def flaky(run: UUID, attempt: UUID, started: float) -> str:
        calls.append(attempt)
        if len(calls) == 1:
            raise ConnectionError("postgresql://user:hunter2@db/ragforge refused")
        return "created"

    retries = sample("ragforge_stage_retries_total", stage="chunking")
    result = execute(flaky)

    assert result.attempts == 2
    assert sample("ragforge_stage_retries_total", stage="chunking") == retries + 1
    first, second = sorted(by_name(spans, "stage.attempt"), key=lambda s: s.start_time)
    (stage_span,) = by_name(spans, "stage.chunking")
    assert first.status.status_code is StatusCode.ERROR
    assert first.attributes["ragforge.retry"] is True
    assert second.status.status_code is not StatusCode.ERROR
    assert stage_span.status.status_code is not StatusCode.ERROR
    assert stage_span.attributes["ragforge.attempts"] == 2
    assert len({first.context.trace_id, second.context.trace_id, stage_span.context.trace_id}) == 1
    assert "hunter2" not in repr([(s.status, s.events) for s in spans.get_finished_spans()])


def test_a_final_failure_ends_the_stage_span_with_the_persistable_message(
    spans: InMemorySpanExporter,
) -> None:
    def broken(run: UUID, attempt: UUID, started: float) -> str:
        raise RuntimeError("secret document text")

    failed = sample("ragforge_stage_runs_total", stage="chunking", status="failed")
    with pytest.raises(RuntimeError):
        execute(broken)

    assert sample("ragforge_stage_runs_total", stage="chunking", status="failed") == failed + 1
    (stage_span,) = by_name(spans, "stage.chunking")
    (attempt_span,) = by_name(spans, "stage.attempt")
    message = persistable_message("chunking", RuntimeError())
    assert stage_span.status.status_code is StatusCode.ERROR
    assert stage_span.status.description == message
    assert [event.name for event in stage_span.events] == ["exception"]
    assert attempt_span.status.status_code is StatusCode.ERROR
    assert attempt_span.attributes["ragforge.retry"] is False
    assert stage_span.attributes["ragforge.outcome"] == "failed"
    assert "secret" not in repr([(s.status, s.events) for s in spans.get_finished_spans()])


def test_exhausted_retries_fail_the_stage(spans: InMemorySpanExporter) -> None:
    def down(run: UUID, attempt: UUID, started: float) -> str:
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        execute(down, max_attempts=2)
    attempts = sorted(by_name(spans, "stage.attempt"), key=lambda s: s.start_time)
    assert [a.attributes["ragforge.retry"] for a in attempts] == [True, False]
    (stage_span,) = by_name(spans, "stage.chunking")
    assert stage_span.attributes["ragforge.attempts"] == 2


def test_object_calls_record_metrics_and_spans(spans: InMemorySpanExporter) -> None:
    ok = sample("ragforge_object_operations_total", operation="put", outcome="ok")
    written = sample("ragforge_object_bytes_total", direction="written")
    with observe_object("put", "bronze") as call:
        call.add_bytes("written", 42)
    assert sample("ragforge_object_operations_total", operation="put", outcome="ok") == ok + 1
    assert sample("ragforge_object_bytes_total", direction="written") == written + 42
    assert sample("ragforge_object_operation_duration_seconds_count", operation="put") >= 1
    (put,) = by_name(spans, "object.put")
    assert put.attributes["ragforge.bucket"] == "bronze"
    assert put.attributes["ragforge.bytes_written"] == 42


def s3_error(code: str) -> S3Error:
    return S3Error(None, code, code, "/", "req", "host")  # type: ignore[arg-type]


def test_object_errors_are_counted_and_reraised_unchanged(spans: InMemorySpanExporter) -> None:
    errors = sample("ragforge_object_operations_total", operation="get", outcome="error")
    error = s3_error("InternalError")
    with pytest.raises(S3Error) as raised, observe_object("get", "silver"):
        raise error
    assert raised.value is error
    assert (
        sample("ragforge_object_operations_total", operation="get", outcome="error") == errors + 1
    )
    (get,) = by_name(spans, "object.get")
    assert get.status.status_code is StatusCode.ERROR


def test_an_expected_error_is_not_a_failure(spans: InMemorySpanExporter) -> None:
    errors = sample("ragforge_object_operations_total", operation="stat", outcome="error")
    ok = sample("ragforge_object_operations_total", operation="stat", outcome="ok")
    with (
        pytest.raises(S3Error),
        observe_object("stat", "silver", tolerate=lambda e: isinstance(e, S3Error)),
    ):
        raise s3_error("NoSuchKey")
    assert sample("ragforge_object_operations_total", operation="stat", outcome="error") == errors
    assert sample("ragforge_object_operations_total", operation="stat", outcome="ok") == ok + 1
    (stat,) = by_name(spans, "object.stat")
    assert stat.status.status_code is not StatusCode.ERROR


def test_vector_calls_record_metrics_and_spans(spans: InMemorySpanExporter) -> None:
    ok = sample("ragforge_vector_operations_total", operation="upsert", outcome="ok")
    failed = sample("ragforge_vector_operations_total", operation="upsert", outcome="error")
    with observe_vector("upsert", "docs_x"):
        pass
    with pytest.raises(ConnectionError), observe_vector("upsert", "docs_x"):
        raise ConnectionError("down")
    assert sample("ragforge_vector_operations_total", operation="upsert", outcome="ok") == ok + 1
    assert (
        sample("ragforge_vector_operations_total", operation="upsert", outcome="error")
        == failed + 1
    )
    assert {s.name for s in spans.get_finished_spans()} == {"vector.upsert"}


def test_model_calls_record_metrics_and_spans(spans: InMemorySpanExporter) -> None:
    model = HashingEmbedder()
    calls = sample(
        "ragforge_model_calls_total", model=model.model, kind="embed_documents", outcome="ok"
    )
    inputs = sample("ragforge_model_inputs_total", model=model.model, kind="embed_documents")
    texts = ["first chunk of text", "second chunk of text"]
    with observe_model(model.model, "embed_documents", len(texts)):
        vectors = model.embed_documents(texts)
    assert len(vectors) == 2
    assert (
        sample(
            "ragforge_model_calls_total", model=model.model, kind="embed_documents", outcome="ok"
        )
        == calls + 1
    )
    assert (
        sample("ragforge_model_inputs_total", model=model.model, kind="embed_documents")
        == inputs + 2
    )
    (call,) = by_name(spans, "model.embed_documents")
    assert call.attributes["ragforge.model"] == "hashing@1"
    assert call.attributes["ragforge.inputs"] == 2
    assert "first chunk" not in repr(call.attributes)


def test_a_failing_model_call_is_an_error(spans: InMemorySpanExporter) -> None:
    errors = sample("ragforge_model_calls_total", model="m@1", kind="rerank", outcome="error")
    with pytest.raises(RuntimeError), observe_model("m@1", "rerank", 3):
        raise RuntimeError("oom")
    assert (
        sample("ragforge_model_calls_total", model="m@1", kind="rerank", outcome="error")
        == errors + 1
    )
    (call,) = by_name(spans, "model.rerank")
    assert call.status.status_code is StatusCode.ERROR


@pytest.mark.parametrize(
    ("statement", "operation"),
    [
        ("SELECT 1", "select"),
        ("  select * from t", "select"),
        ("/* hint */ INSERT INTO t VALUES (1)", "insert"),
        ("-- note\nUPDATE t SET a = 1", "update"),
        ("DELETE FROM t", "delete"),
        ("(SELECT 1) UNION (SELECT 2)", "select"),
        ("WITH x AS (SELECT 1) SELECT * FROM x", "select"),
        ("WITH x AS (SELECT 1) INSERT INTO t SELECT * FROM x", "insert"),
        ("WITH x AS (SELECT 1 FOR UPDATE) SELECT * FROM x", "select"),
        ("CREATE TABLE t (a int)", "other"),
        ("", "other"),
    ],
)
def test_statements_are_classified_by_their_leading_keyword(statement: str, operation: str) -> None:
    assert classify(statement) == operation


def test_instrument_engine_counts_each_statement_once() -> None:
    engine = create_engine("sqlite://")
    assert instrument_engine(engine) is engine
    assert instrument_engine(engine) is engine

    creates = sample("ragforge_db_query_duration_seconds_count", operation="other")
    inserts = sample("ragforge_db_query_duration_seconds_count", operation="insert")
    selects = sample("ragforge_db_query_duration_seconds_count", operation="select")
    errors = sample("ragforge_db_query_errors_total", operation="select")
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE t (a integer)"))
        connection.execute(text("INSERT INTO t VALUES (:a)"), {"a": 7})
        connection.execute(text("SELECT a FROM t")).all()
        with pytest.raises(OperationalError):
            connection.execute(text("SELECT missing FROM t"))
    assert sample("ragforge_db_query_duration_seconds_count", operation="other") == creates + 1
    assert sample("ragforge_db_query_duration_seconds_count", operation="insert") == inserts + 1
    assert sample("ragforge_db_query_duration_seconds_count", operation="select") == selects + 2
    assert sample("ragforge_db_query_errors_total", operation="select") == errors + 1


def test_statement_spans_hold_the_statement_but_not_its_parameters(
    spans: InMemorySpanExporter,
) -> None:
    engine = instrument_engine(create_engine("sqlite://"))
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE t (a text)"))
        connection.execute(text("INSERT INTO t VALUES (:a)"), {"a": "parameter-secret-value"})
    statements = [s for s in spans.get_finished_spans() if s.kind.name == "CLIENT"]
    assert statements, "the observability extra is expected in the test environment"
    assert "parameter-secret-value" not in repr([s.attributes for s in statements])
    assert any("INSERT" in str((s.attributes or {}).get("db.statement", "")) for s in statements)


def test_make_engine_bounds_connection_time_and_instruments_the_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreachable metadata store must fail a scrape before Prometheus gives up on it."""

    captured: dict[str, Any] = {}

    def recording_create_engine(url: str, **kwargs: Any) -> Any:
        captured.update(kwargs, url=url)
        return create_engine("sqlite://")

    monkeypatch.setattr(database_module, "create_engine", recording_create_engine)
    settings = Settings(_env_file=None, database_connect_timeout_seconds=3)

    engine = database_module.make_engine(settings)

    assert captured["url"] == settings.database_url
    assert captured["pool_pre_ping"] is True
    assert captured["connect_args"] == {"connect_timeout": 3}
    assert instrument_engine(engine) is engine  # already instrumented: a no-op
    selects = sample("ragforge_db_query_duration_seconds_count", operation="select")
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    # Counted once although the engine was instrumented twice.
    assert sample("ragforge_db_query_duration_seconds_count", operation="select") == selects + 1
