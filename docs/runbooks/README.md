# Runbooks

One runbook per family of alerts, and two for operations. Every alert in
`infrastructure/prometheus/rules/alerts.yml` has a `runbook_url` annotation that points
at one of these files.

| Runbook | Alerts | Question it answers |
| --- | --- | --- |
| [service-unavailable.md](service-unavailable.md) | `RagforgeApiDown`, `RagforgeMetadataStoreUnavailable`, `RagforgeDatabaseQueryErrors`, `RagforgeObjectStoreErrors`, `RagforgeVectorIndexErrors`, `RagforgeObservabilityTargetDown` | Is something RAGForge depends on, or RAGForge itself, down? |
| [high-failure-rate.md](high-failure-rate.md) | `RagforgeApiHighErrorRatio`, `RagforgePipelineStageFailureRatio`, `RagforgeStageRetryStorm` | Why are requests or pipeline runs failing? |
| [stalled-work.md](stalled-work.md) | `RagforgePipelineRunsStalled`, `RagforgePipelineBacklogNotDraining` | Why is work not finishing, or not starting? |
| [quarantine-spike.md](quarantine-spike.md) | `RagforgeQuarantineSpike` | Why are documents suddenly being rejected? |
| [event-delivery.md](event-delivery.md) | `RagforgeOutboxNotDraining`, `RagforgeDeadLettersOpen` | Why are events not published, or given up on? |
| [lakehouse.md](lakehouse.md) | `RagforgeLakehouseSyncStale`, `RagforgeLakehouseRunFailed`, `RagforgeLakehouseCorpusNotReproducible` | Why is the lakehouse behind or failing, and how is it repaired? |
| [model-migration.md](model-migration.md) | none | How is an embedding model rolled back, and why is a promotion refused? |
| [recovery.md](recovery.md) | none | How are stores restored, indexes rebuilt, events replayed, and documents backfilled? |

## Where to look

| Tool | Address (local) | Use |
| --- | --- | --- |
| Prometheus alerts | <http://localhost:9090/alerts> | What is firing, and the exact expression |
| Alertmanager | <http://localhost:9093> | Grouping, silences |
| Grafana | <http://localhost:3001> | Dashboards `RAGForge / Service` and `RAGForge / Pipeline` |
| Jaeger | <http://localhost:16686> | Traces. A correlation ID is the trace ID: open `/trace/<correlation ID without dashes>` |
| API | <http://127.0.0.1:8000> | `GET /health`, `GET /metrics`, `GET /pipeline/runs`, `GET /pipeline/failures` |

Start the stack with `docker compose --profile observability up -d --wait` and run the
API with `RAGFORGE_OTLP_ENDPOINT=http://localhost:4318` so it exports traces.

## Following one piece of work

Every API response carries `X-Correlation-ID`; every pipeline run records the same ID as
`pipeline_runs.correlation_id`, and it is the OpenTelemetry trace ID of the request, CLI
command, or Dagster run that did the work.

```powershell
uv run ragforge runs --stage embedding --status failed --limit 5   # find the run and its correlation_id
# trace ID = the correlation ID with the dashes removed
Start-Process "http://localhost:16686/trace/<32 hex characters>"
```

## Querying PostgreSQL

The runbooks use `psql` through compose. Replace the statement as needed:

```powershell
docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT status, count(*) FROM pipeline_runs GROUP BY 1"
```

## Thresholds

The thresholds in the alert rules are starting points for a single-node deployment. Each
runbook explains why a threshold is where it is. Change them in the rule file, then run
`infrastructure/prometheus/tests/alerts.test.yml` (see `docs/observability.md`) so the
forced-error tests still pass, and reload Prometheus with
`curl.exe -X POST http://localhost:9090/-/reload`.
