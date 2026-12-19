"""Read model over durable run history: runs with their attempts, and open failures.

Every stage records its runs and attempts in PostgreSQL whichever orchestrator
called it, so this view answers "what ran, what failed, how often" for Dagster
runs, CLI runs, and API calls alike. Correlate a Dagster run with its stage runs
through `correlation_id`, which the Dagster assets set to the Dagster run ID.
"""

from collections import defaultdict
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, text

from ragforge.domain.contracts import PipelineFailure, PipelineRun, StageAttempt
from ragforge.domain.errors import NotFoundError

MAX_LIMIT = 500
_RUN_COLUMNS = (
    "run_id, correlation_id, status, started_at, finished_at, stage, document_id, "
    "input_type, input_id"
)
_ATTEMPT_COLUMNS = (
    "attempt_id, run_id, stage, attempt_number, status, started_at, finished_at, outcome, "
    "duration_seconds, byte_count, error_type, error_message"
)
_FAILURES = """
WITH latest AS (
    SELECT DISTINCT ON (stage, input_type, input_id)
        stage, input_type, input_id, document_id, run_id, status
    FROM pipeline_runs
    WHERE input_id IS NOT NULL AND (CAST(:stage AS text) IS NULL OR stage = :stage)
    ORDER BY stage, input_type, input_id, started_at DESC, run_id DESC
), history AS (
    SELECT r.stage, r.input_type, r.input_id, count(DISTINCT r.run_id) AS run_count,
        count(a.attempt_id) AS attempt_count, min(a.finished_at) AS first_failed_at,
        max(a.finished_at) AS last_failed_at
    FROM pipeline_runs r JOIN stage_attempts a ON a.run_id = r.run_id AND a.status = 'failed'
    WHERE r.input_id IS NOT NULL AND (CAST(:stage AS text) IS NULL OR r.stage = :stage)
    GROUP BY r.stage, r.input_type, r.input_id
)
SELECT l.stage, l.input_type, l.input_id, l.document_id, l.run_id AS latest_run_id,
    l.status AS latest_status, h.run_count, h.attempt_count, h.first_failed_at,
    h.last_failed_at, e.error_type, e.error_message
FROM latest l
JOIN history h USING (stage, input_type, input_id)
CROSS JOIN LATERAL (
    SELECT a.error_type, a.error_message FROM stage_attempts a
    JOIN pipeline_runs r ON r.run_id = a.run_id
    WHERE r.stage = l.stage AND r.input_type = l.input_type AND r.input_id = l.input_id
        AND a.status = 'failed'
    ORDER BY a.finished_at DESC NULLS LAST, a.attempt_number DESC
    LIMIT 1
) e
WHERE CAST(:resolved AS boolean) OR l.status = 'failed'
ORDER BY h.last_failed_at DESC NULLS LAST, l.stage, l.input_id
LIMIT :limit
"""


def _limit(limit: int) -> int:
    if not 0 < limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    return limit


class RunHistory:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def run(self, run: UUID) -> PipelineRun:
        """One run with every attempt, in attempt order."""

        runs = self._runs("run_id = :run", {"run": run}, 1)
        if not runs:
            raise NotFoundError("Run", run)
        return runs[0]

    def runs(
        self,
        *,
        correlation_id: UUID | None = None,
        document_id: UUID | None = None,
        stage: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[PipelineRun]:
        """Runs matching every given filter, most recent first."""

        filters = {
            "correlation_id": correlation_id,
            "document_id": document_id,
            "stage": stage,
            "status": status,
        }
        given = {key: value for key, value in filters.items() if value is not None}
        where = " AND ".join(f"{key} = :{key}" for key in given) or "true"
        return self._runs(where, given, _limit(limit))

    def failures(
        self, *, stage: str | None = None, include_resolved: bool = False, limit: int = 100
    ) -> list[PipelineFailure]:
        """Inputs whose latest run of a stage failed (with `include_resolved`, every input
        that ever failed), with attempt counts and first and last failure times."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text(_FAILURES),
                {"stage": stage, "resolved": include_resolved, "limit": _limit(limit)},
            ).mappings()
            return [PipelineFailure.model_validate(dict(row)) for row in rows]

    def _runs(self, where: str, parameters: dict[str, Any], limit: int) -> list[PipelineRun]:
        with self.engine.connect() as connection:
            rows = [
                dict(row)
                for row in connection.execute(
                    text(
                        f"SELECT {_RUN_COLUMNS} FROM pipeline_runs WHERE {where} "
                        "ORDER BY started_at DESC, run_id DESC LIMIT :limit"
                    ),
                    {**parameters, "limit": limit},
                ).mappings()
            ]
            attempts: dict[UUID, list[StageAttempt]] = defaultdict(list)
            if rows:
                for attempt in connection.execute(
                    text(
                        f"SELECT {_ATTEMPT_COLUMNS} FROM stage_attempts "
                        "WHERE run_id = ANY(CAST(:runs AS uuid[])) ORDER BY attempt_number"
                    ),
                    {"runs": [row["run_id"] for row in rows]},
                ).mappings():
                    attempts[attempt["run_id"]].append(StageAttempt.model_validate(dict(attempt)))
        return [
            PipelineRun.model_validate({**row, "attempts": attempts[row["run_id"]]}) for row in rows
        ]
