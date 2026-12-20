# High failure rate

## Alerts

| Alert | Severity | Fires when | Why this threshold |
| --- | --- | --- | --- |
| `RagforgeApiHighErrorRatio` | critical | more than 5% of requests answer 5xx over 5 minutes, with at least 20 requests in 10 minutes, for 5 minutes | 4xx responses (bad input, not found) never count. The 20-request gate keeps a quiet API from paging on one error |
| `RagforgePipelineStageFailureRatio` | warning | more than 25% of a stage's finished runs failed in 30 minutes, with at least 3 failures, for 10 minutes | Stages run in bursts; a window of 30 minutes smooths them. Failed runs include ones Dagster retried |
| `RagforgeStageRetryStorm` | warning | at least 30 retried attempts (`attempt_number > 1`) of one stage in 15 minutes, for 10 minutes | Transient errors that do not clear: work is repeated instead of finished |

The pipeline alerts read the PostgreSQL-derived metrics, so they cover Dagster and CLI runs,
not only API work. The API alert reads in-process counters of the API process.

## What it means and who is affected

- API 5xx: callers get server errors. Check the dependency alerts in
  [service-unavailable.md](service-unavailable.md) first; they are the usual cause.
- Stage failure ratio: documents are not progressing through the stage. Each failed input is
  an "open failure" until a later run of it succeeds.
- Retry storm: a dependency (MinIO, Qdrant, PostgreSQL, a model) is flaky or slow. The
  retries themselves add load.

## Triage

1. Which stage or route? Grafana `RAGForge / Pipeline` -> "Failure ratio by stage" and
   "Retried attempts"; `RAGForge / Service` -> "Responses by status code" and
   "p95 latency by route".
2. List what is failing, with the latest error for each input:

   ```powershell
   uv run ragforge failures                  # inputs whose latest run failed
   uv run ragforge failures --stage embedding
   curl.exe "http://127.0.0.1:8000/pipeline/failures?stage=embedding"
   uv run ragforge runs --status failed --stage embedding --limit 10
   curl.exe "http://127.0.0.1:8000/pipeline/runs?status=failed&limit=10"
   ```

3. Group the errors in SQL (`error_type`, `error_message` are the safe, persisted messages):

   ```powershell
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT stage, error_type, count(*), max(finished_at) FROM stage_attempts WHERE status = 'failed' AND finished_at > now() - interval '1 hour' GROUP BY 1, 2 ORDER BY 3 DESC"
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT stage, count(*) FILTER (WHERE attempt_number > 1) AS retries, count(*) AS attempts FROM stage_attempts WHERE started_at > now() - interval '1 hour' GROUP BY 1"
   ```

4. Follow one failure end to end. Take `correlation_id` from `ragforge runs` (or the
   `X-Correlation-ID` header of a failing API response), remove the dashes, and open
   `http://localhost:16686/trace/<id>` in Jaeger. The failing span carries the error and its
   parent spans show which request, CLI command, or Dagster run started it. The same ID
   filters runs: `uv run ragforge runs --correlation-id <uuid>` and
   `GET /pipeline/runs?correlation_id=<uuid>`.
5. Permanent errors (invalid input, integrity failures, conflicts) are not retried and
   point at the data or a bug. Transient errors (connections, timeouts, HTTP 408/429/5xx)
   point at a dependency; see its dashboard row and `docker compose logs`.

## Remediation

- Dependency down or slow: fix it ([service-unavailable.md](service-unavailable.md)). Retries
  resume on their own.
- Bad deployment or configuration: roll back, then redo the failed work. Resuming is safe
  because finished stages are checkpointed:

  ```powershell
  uv run ragforge backfill --all --stage embedding      # or document IDs, or --date YYYY-MM-DD
  uv run ragforge status <document-uuid>                # per-stage state of one document
  ```

  In Dagster, rerun the failed partitions.
- Bad input: fix or remove the source, re-ingest, or quarantine it by design; see
  [quarantine-spike.md](quarantine-spike.md).
- Runs killed mid-flight remain `running`; reconciliation marks them failed (`AbandonedRun`)
  after `RAGFORGE_ABANDONED_RUN_SECONDS` so they appear as failures: `uv run ragforge reconcile --repair`.

## Verify recovery

- `uv run ragforge failures` is empty, or only lists inputs you decided to leave.
- Grafana "Failure ratio by stage" falls below 25% as the 30-minute window rolls past the
  failures; the alert resolves after that.
- `curl.exe http://127.0.0.1:8000/pipeline/runs?status=failed&limit=5` shows no new failures.
- The 5xx ratio panel returns to about 0.
