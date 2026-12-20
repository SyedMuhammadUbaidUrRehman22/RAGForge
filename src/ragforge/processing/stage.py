"""Durable, retrying execution of one pipeline stage for one input.

A stage supplies a deterministic attempt function. This module records the run
and one `stage_attempts` row per attempt, retries transient storage and
connection failures with exponential backoff, and fails the run only after the
last attempt. Every stage shares it so their failure semantics match.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import structlog
from minio.error import S3Error
from opentelemetry.util.types import AttributeValue
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy import Connection, Engine
from sqlalchemy.exc import OperationalError
from structlog.contextvars import bound_contextvars
from urllib3.exceptions import HTTPError

from ragforge.domain.errors import ArtifactIntegrityError, ConflictError
from ragforge.observability import record_retry, record_stage
from ragforge.observability.tracing import correlation_scope, current_correlation, span
from ragforge.storage import runs
from ragforge.storage.runs import RunSubject

Outcome = Literal["created", "unchanged", "quarantined"]
AttemptFunction = Callable[[UUID, UUID, float], Outcome]
"""Called with (run_id, attempt_id, attempt start from perf_counter); closes the attempt."""

PERMANENT_S3_CODES = frozenset(
    {"NoSuchKey", "NoSuchBucket", "AccessDenied", "InvalidAccessKeyId", "SignatureDoesNotMatch"}
)
TRANSIENT_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
logger = structlog.get_logger()


@dataclass(frozen=True)
class StageRun:
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    attempts: int


CheckpointState = Literal["done", "quarantined", "pending"]


@dataclass(frozen=True)
class Checkpoint:
    """Whether a stage's deterministic output for one input already exists.

    Derived from authoritative metadata only: computing it never reads objects,
    vectors, or chunk text, so a resumed pipeline can skip finished stages cheaply.
    `output_id` is the identity the stage writes (or wrote) under its configuration.
    """

    stage: str
    input_id: UUID
    output_id: UUID
    quarantine_id: UUID | None
    state: CheckpointState


def checkpoint_state(prior: Outcome | None) -> CheckpointState:
    if prior is None:
        return "pending"
    return "quarantined" if prior == "quarantined" else "done"


def is_transient(error: BaseException) -> bool:
    """Storage and connection failures may succeed on retry; pure computation cannot change."""

    if isinstance(error, S3Error):
        return error.code not in PERMANENT_S3_CODES
    if isinstance(error, UnexpectedResponse):
        return error.status_code in TRANSIENT_HTTP_STATUS
    return isinstance(
        error,
        HTTPError | OperationalError | ConnectionError | TimeoutError | ResponseHandlingException,
    )


def persistable_message(stage: str, error: BaseException) -> str:
    # Messages of these domain errors contain only identifiers; others may hold secrets.
    if isinstance(error, ArtifactIntegrityError | ConflictError):
        return str(error)
    return f"{stage.capitalize()} failed; inspect service logs."


def run_stage(
    engine: Engine,
    stage: str,
    attempt: AttemptFunction,
    *,
    max_attempts: int,
    backoff_seconds: float,
    sleep: Callable[[float], None],
    correlation_id: UUID | None,
    subject: RunSubject,
    context: Mapping[str, str],
) -> StageRun:
    """Record a run and execute attempts until one succeeds or retries are exhausted.

    The final error is re-raised after it is recorded.
    """

    run = uuid4()
    correlation = correlation_id or current_correlation() or uuid4()
    attributes: dict[str, AttributeValue] = {
        "ragforge.stage": stage,
        "ragforge.run_id": str(run),
        "ragforge.input_type": subject.input_type,
        "ragforge.input_id": subject.input_id,
    }
    if subject.document_id is not None:
        attributes["ragforge.document_id"] = str(subject.document_id)
    started = perf_counter()
    with (
        correlation_scope(correlation),
        span(
            f"stage.{stage}",
            attributes,
            failure_message=lambda error: persistable_message(stage, error),
        ) as stage_span,
        bound_contextvars(run_id=str(run), correlation_id=str(correlation), **context),
    ):
        with engine.begin() as connection:
            runs.start_run(connection, run, correlation, stage, subject)
        number = 0
        while True:
            number += 1
            attempt_id = uuid4()
            attempt_started = perf_counter()
            retry = False
            try:
                with span(
                    "stage.attempt",
                    {"ragforge.attempt_number": number, "ragforge.attempt_id": str(attempt_id)},
                    failure_message=lambda error: persistable_message(stage, error),
                ) as attempt_span:
                    try:
                        with engine.begin() as connection:
                            runs.start_attempt(connection, attempt_id, run, stage, number)
                        outcome = attempt(run, attempt_id, attempt_started)
                    except Exception as error:
                        retry = is_transient(error) and number < max_attempts
                        attempt_span.set_attribute("ragforge.retry", retry)
                        _record_failure(
                            engine, stage, run, attempt_id, attempt_started, error, final=not retry
                        )
                        raise
                break
            except Exception as error:
                if not retry:
                    stage_span.set_attributes(
                        {"ragforge.outcome": "failed", "ragforge.attempts": number}
                    )
                    record_stage(stage, "failed", perf_counter() - started)
                    logger.error(
                        f"{stage}_failed", error_type=type(error).__name__, attempts=number
                    )
                    raise
                delay = backoff_seconds * 2 ** (number - 1)
                record_retry(stage)
                logger.warning(
                    f"{stage}_retrying",
                    error_type=type(error).__name__,
                    attempt=number,
                    delay_seconds=delay,
                )
                sleep(delay)
        stage_span.set_attributes({"ragforge.outcome": outcome, "ragforge.attempts": number})
        record_stage(stage, outcome, perf_counter() - started)
        logger.info(f"{stage}_finished", outcome=outcome, attempts=number)
    return StageRun(run, correlation, outcome, number)


def succeed(
    connection: Connection,
    run: UUID,
    attempt: UUID,
    started: float,
    outcome: Outcome,
    byte_count: int,
) -> None:
    """Close a successful attempt and its run, inside the stage's own transaction."""

    runs.finish_attempt(
        connection,
        attempt,
        outcome=outcome,
        duration_seconds=perf_counter() - started,
        byte_count=byte_count,
    )
    runs.finish_run(connection, run, "succeeded")


def _record_failure(
    engine: Engine,
    stage: str,
    run: UUID,
    attempt: UUID,
    started: float,
    error: Exception,
    *,
    final: bool,
) -> None:
    try:
        with engine.begin() as connection:
            runs.finish_attempt(
                connection,
                attempt,
                outcome="failed",
                duration_seconds=perf_counter() - started,
                byte_count=None,
                error=error,
                error_message=persistable_message(stage, error),
            )
            if final:
                runs.finish_run(connection, run, "failed")
    except Exception:
        # The durable running row remains visible if the database is unavailable.
        logger.error(f"{stage}_failure_record_unavailable", error_type=type(error).__name__)
