"""Durable pipeline-run and stage-attempt bookkeeping."""

from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from sqlalchemy import Connection, text

RunStatus = Literal["running", "succeeded", "failed"]
InputType = Literal["source", "version", "normalization", "chunk_set", "embedding_set", "corpus"]


@dataclass(frozen=True)
class RunSubject:
    """What a run worked on: the input it read and, when it has one, its document."""

    input_type: InputType
    input_id: str
    document_id: UUID | None = None


@dataclass(frozen=True)
class FinishedRun:
    correlation_id: UUID
    stage: str | None
    document_id: UUID | None
    input_id: str | None


def start_run(
    connection: Connection,
    run: UUID,
    correlation: UUID,
    stage: str | None = None,
    subject: RunSubject | None = None,
) -> None:
    connection.execute(
        text(
            "INSERT INTO pipeline_runs (run_id, correlation_id, status, stage, document_id, "
            "input_type, input_id) VALUES (:run, :correlation, 'running', :stage, :document, "
            ":input_type, :input_id)"
        ),
        {
            "run": run,
            "correlation": correlation,
            "stage": stage,
            "document": subject.document_id if subject else None,
            "input_type": subject.input_type if subject else None,
            "input_id": subject.input_id if subject else None,
        },
    )


def start_attempt(
    connection: Connection, attempt: UUID, run: UUID, stage: str, number: int
) -> None:
    connection.execute(
        text(
            "INSERT INTO stage_attempts (attempt_id, run_id, stage, attempt_number, status) "
            "VALUES (:attempt, :run, :stage, :number, 'running')"
        ),
        {"attempt": attempt, "run": run, "stage": stage, "number": number},
    )


def finish_attempt(
    connection: Connection,
    attempt: UUID,
    *,
    outcome: str,
    duration_seconds: float,
    byte_count: int | None,
    error: BaseException | None = None,
    error_message: str | None = None,
) -> None:
    """Close an attempt. Callers choose an error message that is safe to persist."""

    connection.execute(
        text(
            "UPDATE stage_attempts SET status=:status, finished_at=now(), byte_count=:bytes, "
            "duration_seconds=:duration, outcome=:outcome, error_type=:error_type, "
            "error_message=:error_message WHERE attempt_id=:attempt"
        ),
        {
            "attempt": attempt,
            "status": "failed" if error else "succeeded",
            "bytes": byte_count,
            "duration": duration_seconds,
            "outcome": outcome,
            "error_type": type(error).__name__ if error else None,
            "error_message": error_message if error else None,
        },
    )


def finish_run(connection: Connection, run: UUID, status: RunStatus) -> FinishedRun:
    row = connection.execute(
        text(
            "UPDATE pipeline_runs SET status=:status, finished_at=now() WHERE run_id=:run "
            "RETURNING correlation_id, stage, document_id, input_id"
        ),
        {"run": run, "status": status},
    ).one()
    return FinishedRun(*row)
