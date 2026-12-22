# Operational observability (M7)

M7 adds traces, Prometheus metrics, Grafana dashboards, alert rules, and runbooks.
One correlation ID follows a unit of work through the API, the CLI, and Dagster,
and it is also the trace ID. Pipeline alerts read state from PostgreSQL, so they
see work from every process ([ADR-014](adrs/014-correlated-telemetry.md)).

## Running the stack

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "<choose one>"
docker compose --profile observability up -d --wait
$env:RAGFORGE_SERVICE_NAME = "ragforge-api"
$env:RAGFORGE_OTLP_ENDPOINT = "http://localhost:4318"
uv sync --extra observability
uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000
```

| Service | Address | Notes |
| --- | --- | --- |
| Prometheus | http://localhost:9090 | scrapes the API at `host.docker.internal:8000` every 15 s |
| Alertmanager | http://localhost:9093 | groups alerts; its `default` receiver notifies nobody |
| Grafana | http://localhost:3001 | user `admin`; dashboards `RAGForge / Service` and `RAGForge / Pipeline` |
| Jaeger | http://localhost:16686 | OTLP on 4317 (gRPC) and 4318 (HTTP); in-memory storage |

Everything binds to 127.0.0.1. Prometheus, Alertmanager, and Grafana keep their
data in named volumes. Jaeger's traces are lost when its container restarts.

## Settings

| Variable | Default | Effect |
| --- | --- | --- |
| `RAGFORGE_SERVICE_NAME` | `ragforge` | `service.name` of the process's spans |
| `RAGFORGE_OTLP_ENDPOINT` | unset | OTLP/HTTP base URL; unset exports no spans |
| `RAGFORGE_TRACE_SAMPLE_RATIO` | `1.0` | share of new traces sampled; child spans follow their parent |
| `RAGFORGE_STALLED_RUN_SECONDS` | `1800` | a run still `running` after this long counts as stalled |
| `RAGFORGE_STATE_METRICS` | `true` | serve the PostgreSQL-derived metrics from the API's `/metrics` |
| `RAGFORGE_DATABASE_CONNECT_TIMEOUT_SECONDS` | `5` | opening a metadata-store connection gives up after this long |

OTLP export needs the `observability` extra. The extra also provides the SQL
statement spans. Without it, tracing still works in-process: correlation IDs,
log fields, and metrics are unchanged, and no spans are exported.

## Correlation IDs and traces

A correlation ID is a UUID, and its 32 hex digits are the trace ID.

- **API.** `X-Correlation-ID` on a request sets the ID. A request without it gets
  a fresh ID. A value that is not a UUID gets a 422. Every response, errors
  included, echoes the ID in `X-Correlation-ID`. An incoming W3C `traceparent`
  takes precedence for the trace ID, and the correlation ID then stays on every
  span as `ragforge.correlation_id`.
- **CLI.** Each command is one trace. `--correlation-id` sets the ID on
  `ingest`, `reprocess`, `build`, `backfill`, `reconcile`, `retrieve`, and the
  `lakehouse` commands that write (`sync`, `evolve`, `backfill`, `maintain`,
  `validate`).
  On `runs`, the same option filters runs by that ID.
- **Dagster.** A run uses its `ragforge/correlation_id` tag, else its run ID. The
  document sensor tags each run with the correlation ID of the ingestion run
  that created the version. A document uploaded through the API is then
  processed by Dagster under the upload's correlation ID, in the same trace.
- **Stages.** `run_stage`, ingestion, retrieval, and `DocumentPipeline.run` use
  the caller's ID, else the current scope's ID, else a new one. A pipeline run
  without an ID uses one for all its stages.
- **Logs.** Every structured log line carries `correlation_id`, and inside a
  span also `trace_id` and `span_id`.

The fastest way from a failure to its trace:

1. Take the ID from the response header, a log line, or
   `uv run ragforge runs --status failed`.
2. Remove the dashes.
3. Open `http://localhost:16686/trace/<hex>`. In Grafana, type it into the
   Trace ID box on either dashboard.

### Spans

| Span | Attributes |
| --- | --- |
| `<METHOD> <route template>` (server) | `http.request.method`, `url.path`, `http.route`, `http.response.status_code` |
| `cli.<command>` | `cli.command` |
| `dagster.step` | `dagster.run_id`, `dagster.asset` or `dagster.op`, `dagster.partition` |
| `pipeline.run` | `ragforge.document_id`, `ragforge.stages`; events `stage_skipped`, `stage_blocked` |
| `stage.<stage>`, `stage.attempt` | stage, run, input, document, attempt number, outcome, retry |
| `object.<operation>` | `ragforge.bucket`, bytes read or written |
| `vector.<operation>` | `ragforge.collection` |
| `model.<embed_documents/embed_query/rerank>` | `ragforge.model`, `ragforge.inputs` |
| `retrieval.<retrieve/lexical/vector/fusion/rerank>` | method, limit, query length, hits; depth and candidates per method |
| `reconciliation.<check>` | `ragforge.check`, `ragforge.repair`, findings, repairs |
| `lakehouse.<operation>` | `ragforge.table` |
| SQL statements (with the extra) | statement text, never bound values |

A failed span has ERROR status and one `exception` event. The event holds the
exception type and, for stage attempts, the message that `stage_attempts` already
stores. Raw exception messages are never recorded: they can contain a DSN, a
credential, or document text. A missing object on a stat or a read is recorded as
`ok`, with `ragforge.expected_error` set. The store answered correctly, so this
does not count as an object-store error.

`/metrics` and `/health` are counted in the HTTP metrics but never traced, so
scrapes and probes do not fill the trace store.

## Metrics

`GET /metrics` serves two kinds of series.

**In-process series** describe work done by the process serving them, which is
the API for the scraped job:

- HTTP: `ragforge_http_requests_total{method,route,status_code}`,
  `ragforge_http_request_duration_seconds{method,route}`,
  `ragforge_http_requests_in_progress{method}`. `route` is the route template
  (`/documents/{document_id}`) or `unmatched`, so the label set stays bounded.
- SQL: `ragforge_db_query_duration_seconds{operation}` and
  `ragforge_db_query_errors_total{operation}`. The operation is the leading verb:
  select, insert, update, delete, or other.
- Object storage: `ragforge_object_operations_total{operation,outcome}`,
  `ragforge_object_operation_duration_seconds{operation}`,
  `ragforge_object_bytes_total{direction}`.
- Vector index: `ragforge_vector_operations_total{operation,outcome}`,
  `ragforge_vector_operation_duration_seconds{operation}`.
- Models: `ragforge_model_calls_total{model,kind,outcome}`,
  `ragforge_model_call_duration_seconds{model,kind}`,
  `ragforge_model_inputs_total{model,kind}`.
- Lakehouse: `ragforge_lakehouse_operations_total{operation,outcome}` and
  `ragforge_lakehouse_operation_duration_seconds{operation}`, one observation per
  Iceberg table operation: load, create, append, replace, evolve, scan, plan,
  rollback, tag, untag, expire, or inspect. Lakehouse work runs in the CLI and
  Dagster, which Prometheus does not scrape.
- The per-stage, retrieval, quarantine, embedding, and reconciliation metrics of
  M1 to M6, and `ragforge_build_info{version}`.

**State series** are read from PostgreSQL by `StateCollector` at scrape time.
They cover work done by any process (API, CLI, or Dagster):

| Series | Meaning |
| --- | --- |
| `ragforge_pipeline_runs_finished_total{stage,status}` | finished runs: throughput and failure rate |
| `ragforge_stage_attempts_finished_total{stage,status}` | finished attempts |
| `ragforge_stage_attempt_retries_total{stage}` | attempts after a run's first |
| `ragforge_quarantine_records_total{stage}` | quarantine volume |
| `ragforge_pipeline_open_failures{stage}` | inputs whose latest run failed |
| `ragforge_pipeline_runs_running{stage}`, `ragforge_pipeline_runs_stalled{stage}` | running runs, and those running past the stalled threshold |
| `ragforge_pipeline_oldest_running_seconds{stage}` | age of the oldest running run |
| `ragforge_pipeline_last_success_timestamp_seconds{stage}` | time of the last succeeded run |
| `ragforge_backlog_documents{stage}` | queue depth: current versions ready for a stage but without its output; embedding and indexing follow the serving model |
| `ragforge_documents{lifecycle_state}` | documents by state |
| `ragforge_stored_records{kind}`, `ragforge_storage_bytes{layer}` | storage growth per artifact kind and per layer (bronze, silver, gold, vectors) |
| `ragforge_outbox_pending`, `ragforge_outbox_oldest_pending_seconds` | due events that no relay has published, and how long the oldest has been due (M8) |
| `ragforge_event_deliveries{consumer,status}` | remembered event deliveries: `processing`, `retrying`, `processed`, `dead` |
| `ragforge_dead_letters_open{consumer}` | dead letters waiting for a replay or a discard |
| `ragforge_lakehouse_pending_records{table}` | records of PostgreSQL that the next sync exports, per history table |
| `ragforge_lakehouse_source_timestamp_seconds` | when the latest lakehouse commit read PostgreSQL; no sample before the first commit |
| `ragforge_lakehouse_commits{state}` | commits: `retained` (readable) and `expired` |
| `ragforge_lakehouse_table_rows{table}`, `ragforge_lakehouse_table_files{table}`, `ragforge_lakehouse_table_bytes{table}` | rows, data files, and data file bytes of each table in the latest commit |
| `ragforge_lakehouse_evaluation_pins{status}` | recorded evaluations: `pinned`, `diverged`, `released` |
| `ragforge_serving_model_info{model}` | 1 for the embedding model that serves (M10) |
| `ragforge_model_migrations{status}` | model migrations by status |
| `ragforge_model_migration_documents{state}` | documents of the open migration's candidate index: `indexed`, `quarantined`, `pending` |
| `ragforge_state_scrape_success`, `ragforge_state_scrape_duration_seconds` | whether the state queries succeeded, and how long they took |

The `_total` counts come from rows that are never deleted, so they behave as
counters. `ragforge_stored_records` and `ragforge_storage_bytes` are gauges: they
fall when garbage collection deletes sets, vectors, and lexical texts.
`ragforge_event_deliveries` is a gauge too, because finished deliveries expire. The
event metrics are zero while events are off ([events.md](events.md)).
The lakehouse series ([lakehouse.md](lakehouse.md)) are zero until the lakehouse is
used, and need no lakehouse extra. A deleted document only changes the state tables,
so it adds nothing to the pending records. The stage series include the stages
`lakehouse_sync`, `lakehouse_evolution`, `lakehouse_backfill`,
`lakehouse_maintenance`, and `lakehouse_validation`.

The queries run in one read-only transaction with a statement timeout, and their
results are cached for 5 s. The storage totals, which scan `chunks`, and the
pending lakehouse records, which scan the history tables' sources, are cached for
60 s. When PostgreSQL is unreachable, the collector reports
`ragforge_state_scrape_success 0` and the scrape still succeeds. The connect
timeout makes that report arrive within Prometheus's 10 s scrape timeout.

## Dashboards

Both dashboards are provisioned from `infrastructure/grafana/` and cannot be
edited in the UI. To change one, edit its JSON file. Grafana reloads the files
every 30 s.

- **RAGForge / Service:** API traffic, errors, and latency by route; SQL, object
  storage, vector index, and model calls; retrieval.
- **RAGForge / Pipeline:** throughput and failures by stage, retries,
  quarantine, backlog, stalled runs, storage growth, embeddings,
  reconciliation, events, the lakehouse, and embedding models. Its two Iceberg
  operation panels stay empty unless a scraped process works on the lakehouse.

## Alerts and runbooks

`infrastructure/prometheus/rules/alerts.yml` defines 17 alerts. Each one links to
a runbook in [runbooks/](runbooks/README.md).

| Runbook | Alerts |
| --- | --- |
| [Service unavailable](runbooks/service-unavailable.md) | `RagforgeApiDown`, `RagforgeMetadataStoreUnavailable`, `RagforgeDatabaseQueryErrors`, `RagforgeObjectStoreErrors`, `RagforgeVectorIndexErrors`, `RagforgeObservabilityTargetDown` |
| [High failure rate](runbooks/high-failure-rate.md) | `RagforgeApiHighErrorRatio`, `RagforgePipelineStageFailureRatio`, `RagforgeStageRetryStorm` |
| [Stalled work](runbooks/stalled-work.md) | `RagforgePipelineRunsStalled`, `RagforgePipelineBacklogNotDraining` |
| [Quarantine spike](runbooks/quarantine-spike.md) | `RagforgeQuarantineSpike` |
| [Event delivery](runbooks/event-delivery.md) | `RagforgeOutboxNotDraining`, `RagforgeDeadLettersOpen` |
| [Lakehouse](runbooks/lakehouse.md) | `RagforgeLakehouseSyncStale`, `RagforgeLakehouseRunFailed`, `RagforgeLakehouseCorpusNotReproducible` |

The recording rules in `rules/recording.yml` define the ratios that both the
alerts and the dashboards use. API traffic rules leave out `/metrics` and
`/health`: Prometheus calls them several times a minute even on an idle API.

Tests:

```powershell
docker run --rm -v "${PWD}/infrastructure/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.17.0 test rules /etc/prometheus/tests/alerts.test.yml
```

- `infrastructure/prometheus/tests/alerts.test.yml` gives every alert a forced
  error that must fire it and healthy input that must not. CI runs it with
  promtool.
- `tests/unit/test_observability_assets.py` checks that every metric named by a
  rule or a dashboard is exported, that every alert has a runbook, and that the
  provisioning files parse.
- `tests/integration/test_metrics_endpoint.py` forces a real normalization
  failure through the API. It checks that `/metrics` then shows the series the
  alerts read.

## Limitations

- **Traces.**
  - Jaeger runs with in-memory storage and no retention settings, which suits
    development only.
  - Grafana opens traces by ID. Its Jaeger "Save & test" button reports a 404,
    and service search fails, because Grafana 13 calls a legacy endpoint that
    Jaeger 2.23 no longer serves. Search traces in Jaeger's own UI.
  - A trace can have several root spans, one per process (API, sensor, Dagster
    step). They share the trace ID but are not nested.
  - Sampling is per trace, so a sampled-out correlation ID is missing from every
    process.
- **Metrics.**
  - The state series assume a single API replica. Several replicas would each
    report the same counts.
  - Prometheus scrapes the API only. Dagster and CLI processes have no scrape
    target: their work is visible through the state series, and their
    in-process latencies are not.
  - A `(route, status_code)` pair appears only when it first occurs. Prometheus
    `rate()` uses the first sample as a baseline, so the first burst of a new
    error code is not counted. Later errors are.
  - Alertmanager's receiver has no notifier. Alerts are visible in Prometheus,
    Alertmanager, and Grafana but are not sent anywhere. Add an email, chat, or
    webhook config to the `default` receiver to page someone.
