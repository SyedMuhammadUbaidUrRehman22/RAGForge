# Stalled work

## Alerts

| Alert | Severity | Fires when | Why this threshold |
| --- | --- | --- | --- |
| `RagforgePipelineRunsStalled` | warning | `ragforge_pipeline_runs_stalled > 0` for 5 minutes | The metric already counts only runs still `running` after `RAGFORGE_STALLED_RUN_SECONDS` (default 1800 s); the 5 minutes only filters scrape noise |
| `RagforgePipelineBacklogNotDraining` | warning | `ragforge_backlog_documents > 0` for a stage and no run of that stage succeeded in 2 hours, for 30 minutes | Without a success there is nothing to drain the queue. A stage that has never succeeded alerts too. The 2 hour window assumes work arrives at least that often; a stage with a long quiet period and a standing backlog will alert |

Lower `RAGFORGE_STALLED_RUN_SECONDS` for stages that normally take seconds; raise it before a
large backfill that legitimately runs for hours.

## What it means and who is affected

- **Stalled run:** a run started, never finished, and recorded no failure. Usually the
  process was killed (restart, out of memory, Dagster worker lost) or is hung on a
  dependency. The document's stage is not done and its checkpoint is still pending.
- **Backlog not draining:** documents wait for a stage and nothing is processing them:
  schedules or the sensor are off, the Dagster daemon is down, or the stage keeps failing
  before it can succeed.

## Triage

1. Which stage? Grafana `RAGForge / Pipeline` -> "Stalled runs by stage", "Backlog by stage",
   "Time since last success", "Oldest running run".
2. Look at the stuck runs:

   ```powershell
   uv run ragforge runs --status running --stage chunking --limit 20
   curl.exe "http://127.0.0.1:8000/pipeline/runs?status=running&limit=20"
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT run_id, stage, document_id, correlation_id, started_at, now() - started_at AS age FROM pipeline_runs WHERE status = 'running' ORDER BY started_at LIMIT 20"
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT run_id, stage, attempt_number, status, started_at, error_type FROM stage_attempts WHERE run_id = '<run_id>' ORDER BY attempt_number"
   ```

3. Is the process that owned the run still alive? A run whose Dagster run or CLI command is
   gone is abandoned. Open its trace with the correlation ID (dashes removed):
   `http://localhost:16686/trace/<id>`. A trace that ends abruptly, with no closing span,
   confirms the process died; a long span points at the slow dependency.
4. For a backlog: is anything scheduled to process it? Open Dagster (`dagster dev` on
   <http://localhost:3000>). The sensor and schedules start stopped; enable
   `document_sensor` and `daily_documents_schedule`. Check the daemon is running.
   Check whether the stage fails immediately (`uv run ragforge failures --stage <stage>`),
   which makes it high-failure rather than stalled: see [high-failure-rate.md](high-failure-rate.md).
   If this deployment uses events (`RAGFORGE_EVENTS_ENABLED`), check that
   `ragforge events relay` and `ragforge events work` are running, and read
   `uv run ragforge events status`. Unpublished events or dead letters are covered by
   [event-delivery.md](event-delivery.md).
5. Which documents wait?

   ```powershell
   uv run ragforge status <document-uuid>
   ```

## Remediation

- Mark abandoned runs failed so they show up as failures and can be retried. Runs older than
  `RAGFORGE_ABANDONED_RUN_SECONDS` (default 6 hours) are repaired by:

  ```powershell
  uv run ragforge reconcile --check runs                            # report
  uv run ragforge reconcile --check runs --repair --abandoned-after 1800
  curl.exe -X POST http://127.0.0.1:8000/reconciliation -H "Content-Type: application/json" -d '{\"repair\": true, \"checks\": [\"runs\"], \"abandoned_after_seconds\": 1800}'
  ```

  Only use a short `--abandoned-after` when you know nothing legitimate is still running;
  a run that finishes meanwhile keeps its outcome.
- Redo the work. Checkpoints resume at the failed stage and do nothing for finished stages:

  ```powershell
  uv run ragforge backfill --all --stage chunking
  uv run ragforge backfill <document-uuid>
  ```

- Backlog without a scheduler: start the Dagster daemon, enable the sensor and schedules, or
  backfill by hand with the command above. With events, start the workers:
  `uv run ragforge events work`. Documents ingested while events were off have no event and
  need the backfill.

## Verify recovery

- `ragforge_pipeline_runs_stalled` is 0 for every stage and "Oldest running run" is small.
- `uv run ragforge runs --status running` shows only recent runs.
- "Backlog by stage" falls and "Succeeded runs per stage (2h)" is above 0.
- `uv run ragforge reconcile` reports no `abandoned_run` findings.
