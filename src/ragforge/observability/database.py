"""SQL statement metrics and spans for SQLAlchemy engines."""

import re
import weakref
from time import perf_counter

import structlog
from sqlalchemy import Engine, event
from sqlalchemy.engine import Connection, ExceptionContext
from sqlalchemy.engine.interfaces import DBAPICursor, ExecutionContext

from ragforge.observability import DB_QUERY_DURATION, DB_QUERY_ERRORS

OPERATIONS = ("select", "insert", "update", "delete")
_STARTED = "_ragforge_started"
_LEADING = re.compile(r"\A(?:\s+|\(|--[^\n]*\n?|/\*.*?\*/)+", re.DOTALL)
_WORD = re.compile(r"[A-Za-z]+")
_CTE_VERB = re.compile(r"(?<!for )\b(insert\s+into|update\s+\w|delete\s+from)", re.IGNORECASE)
_INSTRUMENTED: "weakref.WeakSet[Engine]" = weakref.WeakSet()
logger = structlog.get_logger()


def classify(statement: str) -> str:
    """Metric label for a statement: its leading keyword when it is a DML verb, else `other`.

    A `WITH` statement counts as the first insert, update, or delete it contains,
    and as a select when it has none.
    """

    stripped = _LEADING.sub("", statement, count=1)
    match = _WORD.match(stripped)
    word = match.group(0).lower() if match else ""
    if word in OPERATIONS:
        return word
    if word == "with":
        verb = _CTE_VERB.search(stripped)
        return verb.group(1).split()[0].lower() if verb else "select"
    return "other"


def instrument_engine(engine: Engine) -> Engine:
    """Record statement metrics and, with the `observability` extra, spans for `engine`.

    Idempotent: instrumenting an engine twice records each statement once.
    """

    if engine in _INSTRUMENTED:
        return engine
    _INSTRUMENTED.add(engine)
    event.listen(engine, "before_cursor_execute", _before_execute)
    event.listen(engine, "after_cursor_execute", _after_execute)
    event.listen(engine, "handle_error", _handle_error)
    _trace_statements(engine)
    return engine


def _before_execute(
    connection: Connection,
    cursor: DBAPICursor,
    statement: str,
    parameters: object,
    context: ExecutionContext | None,
    executemany: bool,
) -> None:
    if context is not None:
        setattr(context, _STARTED, perf_counter())


def _after_execute(
    connection: Connection,
    cursor: DBAPICursor,
    statement: str,
    parameters: object,
    context: ExecutionContext | None,
    executemany: bool,
) -> None:
    started = getattr(context, _STARTED, None)
    if started is not None:
        DB_QUERY_DURATION.labels(operation=classify(statement)).observe(perf_counter() - started)


def _handle_error(exception_context: ExceptionContext) -> None:
    statement = exception_context.statement
    started = getattr(exception_context.execution_context, _STARTED, None)
    if statement is None or started is None:
        return  # not a statement failure, e.g. the connection could not be opened
    operation = classify(statement)
    DB_QUERY_DURATION.labels(operation=operation).observe(perf_counter() - started)
    DB_QUERY_ERRORS.labels(operation=operation).inc()


def _trace_statements(engine: Engine) -> None:
    """One client span per statement from OpenTelemetry's SQLAlchemy instrumentation.

    The span carries the statement text, never its bound parameter values. The
    engine is traced directly rather than through `SQLAlchemyInstrumentor`: that
    instrumentor is a process-wide singleton that patches `create_engine`, so a
    second engine instrumented by it would be silently skipped.
    """

    try:
        from opentelemetry import metrics, trace
        from opentelemetry.instrumentation.sqlalchemy.engine import EngineTracer
        from opentelemetry.semconv.metrics import MetricInstruments

        usage = metrics.get_meter("ragforge").create_up_down_counter(
            MetricInstruments.DB_CLIENT_CONNECTIONS_USAGE, unit="connections"
        )
        EngineTracer(  # type: ignore[no-untyped-call]
            trace.get_tracer("ragforge.db"), engine, usage, enable_commenter=False
        )
    except ImportError:
        logger.debug("sqlalchemy_tracing_unavailable", detail="install the observability extra")
    except Exception:  # an incompatible instrumentation release must not break the engine
        logger.warning("sqlalchemy_tracing_failed")
