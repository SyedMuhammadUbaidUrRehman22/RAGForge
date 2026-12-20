# Service unavailable

## Alerts

| Alert | Severity | Fires when | Why this threshold |
| --- | --- | --- | --- |
| `RagforgeApiDown` | critical | `up{job="ragforge-api"} == 0` for 2 minutes | Two missed scrapes at 15 s cover a restart; two minutes is a real outage |
| `RagforgeMetadataStoreUnavailable` | critical | `ragforge_state_scrape_success == 0` for 2 minutes | The API is up but its scrape-time PostgreSQL query fails, so every pipeline metric is stale |
| `RagforgeDatabaseQueryErrors` | warning | at least 5 failed SQL statements in 10 minutes, for 5 minutes | One failed statement is noise; a steady trickle is a failing database or a bad migration |
| `RagforgeObjectStoreErrors` | critical | more than 25% of MinIO operations fail and at least 5 failures in 10 minutes, for 10 minutes | The volume gate stops one failure on an idle system from alerting |
| `RagforgeVectorIndexErrors` | critical | same condition for Qdrant operations | Same |
| `RagforgeObservabilityTargetDown` | warning | Alertmanager target down for 5 minutes | Alerts would not be delivered |

If Prometheus itself is down nothing alerts. Check <http://localhost:9090/-/healthy>
when Grafana shows no data.

## What it means and who is affected

- **API down:** no ingestion, retrieval, or status requests through HTTP. Dagster and CLI
  work is unaffected unless the dependency below it is also down.
- **Metadata store:** PostgreSQL is the source of truth (ADR-001). Nothing can record or
  checkpoint a run. Metrics from the API show the last good values until the scrape recovers.
- **Object store or vector index:** ingestion and normalization (MinIO), indexing and vector
  retrieval (Qdrant) fail. Stages retry transient errors, so failed runs and retries follow;
  see [high-failure-rate.md](high-failure-rate.md).

## Triage

1. Which dependency is down?

   ```powershell
   docker compose ps
   curl.exe -s http://127.0.0.1:8000/health      # {"status":"ok"} or a 5xx naming nothing sensitive
   curl.exe -s http://127.0.0.1:8000/metrics | Select-String "ragforge_state_scrape_success|ragforge_build_info"
   ```

2. Is the API process running and bound to port 8000? Prometheus scrapes
   `host.docker.internal:8000`, so an API started on another port or on a different
   interface than `127.0.0.1`/`0.0.0.0` shows as down even though it works.
   Start it with `uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000`.
   From inside compose: `docker compose exec prometheus wget -qO- http://host.docker.internal:8000/health`.
3. Dependency health:

   ```powershell
   docker compose logs --tail 50 postgres minio qdrant
   docker compose exec postgres pg_isready -U ragforge -d ragforge
   curl.exe -s http://localhost:6333/readyz
   curl.exe -s http://localhost:9000/minio/health/live
   ```

4. Which statements or operations fail? In Grafana `RAGForge / Service` read the
   PostgreSQL, Object storage, and Vector index rows. Then find a failing request and open
   its trace (error spans are marked): take the `X-Correlation-ID` from a failing response,
   remove the dashes, and open `http://localhost:16686/trace/<id>`.

## Remediation

- API: fix the cause shown in its log (JSON lines on stderr), then restart it. Stage
  checkpoints make restarts safe.
- PostgreSQL / MinIO / Qdrant: `docker compose up -d --wait postgres minio qdrant`. Never
  `docker compose down -v`; that deletes the data volumes.
- A bad migration: `uv run alembic current`, then `uv run alembic upgrade head`.
- Alertmanager: `docker compose --profile observability up -d --wait alertmanager`.
- After a dependency outage, run reconciliation to find drift between PostgreSQL and the
  derived stores: `uv run ragforge reconcile`, then `uv run ragforge reconcile --repair`.

## Verify recovery

- `up{job="ragforge-api"}` is 1 and `ragforge_state_scrape_success` is 1 (Grafana
  `RAGForge / Service`, Overview row).
- `GET /health` returns `{"status":"ok"}`.
- The alert leaves <http://localhost:9090/alerts> within the `for:` window plus one
  evaluation (15 s).
- `uv run ragforge failures` shows no new failures after the recovery time, and
  `uv run ragforge reconcile` finds nothing.
