# ADR-014: Correlation IDs as trace IDs, and state metrics from PostgreSQL

Status: Accepted

## Context

M7 completes the operational stack: traces, dashboards, alerts, and runbooks.
Through M6, RAGForge had structured logs, a correlation ID on every run, and
Prometheus counters in the process that did the work.

- One unit of work crosses processes. A document ingested by `POST /documents`
  is normalized, chunked, embedded, and indexed by a Dagster run, whose steps may
  run in subprocesses that exit after one step. W3C trace context does not
  survive that hop: the sensor that requests the run is not inside the request.
- `pipeline_runs.correlation_id` already groups the runs of one unit of work, in
  PostgreSQL, whichever adapter started them (ADR-013).
- Counters in a Dagster step process die with it. The API's `/metrics` sees only
  the API's own work, so alerts on in-process counters would miss every
  orchestrated failure.
- Exception messages can hold connection strings, credentials, or document text.
  `stage_attempts` already stores only safe messages (ADR-006).

## Decision

- A correlation ID is a trace ID.
  - `correlation_scope(id)` installs a custom SDK ID generator: a root span
    started inside the scope takes the UUID's 128 bits as its trace ID.
  - The API middleware, each CLI command, each Dagster step, and `run_stage`
    open a correlation scope, so one ID names one trace in every process,
    with no context to carry between them.
  - The document sensor tags each run with the correlation ID of the ingestion
    run that created the version (`ragforge/correlation_id`). A Dagster run
    without the tag uses its run ID, as in M6.
  - An incoming `traceparent` still wins. The correlation ID then stays on every
    span as `ragforge.correlation_id`.
- Spans never carry exception messages. A failed span gets ERROR status and an
  `exception` event with the type, plus a message only when the caller passes
  a safe one, such as the attempt's persistable message.
- Pipeline alerts use state derived from PostgreSQL at scrape time.
  - `observability.state.StateCollector` counts finished runs, attempts,
    retries, quarantine records, open failures, stalled runs, backlog, and
    stored bytes with aggregate queries in one bounded, read-only transaction.
  - Run, attempt, and quarantine rows are never deleted, so their counts are
    valid Prometheus counters.
  - When PostgreSQL is down, the collector reports
    `ragforge_state_scrape_success 0` instead of failing the scrape.
- In-process metrics remain for what only the process can see: HTTP latency,
  SQL statement latency, object-store, vector-index, and model-call latency and
  errors.
- A missing object answered by the store counts as a successful operation. Only
  failures of the store itself (unreachable, refused, server errors) count as
  object-store errors. A missing artifact surfaces as the failed stage that
  needed it.
- `/metrics` and `/health` are counted but not traced, and the API traffic
  recording rules exclude them, so scrapes neither fill the trace store nor
  satisfy the error alert's volume guard.
- The OpenTelemetry API and SDK are core dependencies. OTLP export and the
  SQLAlchemy instrumentation stay in the `observability` extra, and their
  absence disables them without errors.
- Prometheus, Alertmanager, Grafana, and Jaeger are provisioned from
  `infrastructure/` under a Compose profile. promtool unit tests drive every
  alert with a simulated failure, and a unit test checks that dashboards and
  rules name only metrics the code exports.

## Consequences

- A correlation ID from an API response, a log line, or `pipeline_runs` opens
  the whole trace in Jaeger directly, across the API and Dagster.
- Pipeline alerts work whether the API, the CLI, or Dagster did the work, and
  they keep working after a process restart.

The costs:

- Every scrape of `/metrics` queries PostgreSQL. A short cache and a statement
  timeout bound the load.
- One trace may have several root spans, one per process. Backends show them
  side by side rather than nested.
- Sampling by trace ID ratio samples whole correlation IDs, not requests.
- The state series assume one API replica. Several replicas would each report
  the same database counts.
- Dagster and CLI processes are not scraped. Their throughput and failures are
  visible through the state series, and their in-process latencies are not.
