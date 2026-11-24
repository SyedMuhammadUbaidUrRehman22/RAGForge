"""Durable pipeline-run and stage-attempt bookkeeping."""

from typing import Literal
from uuid import UUID

from sqlalchemy import Connection, text

RunStatus = Literal["running", "succeeded", "failed"]


def start_run(connection: Connection, run: UUID, correlation: UUID) -> None:
    connection.execute(
        text(
            "INSERT INTO pipeline_runs (run_id, correlation_id, status) "
            "VALUES (:run, :correlation, 'running')"
        ),
        {"run": run, "correlation": correlation},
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


def finish_run(connection: Connection, run: UUID, status: RunStatus) -> None:
    connection.execute(
        text("UPDATE pipeline_runs SET status=:status, finished_at=now() WHERE run_id=:run"),
        {"run": run, "status": status},
    )
