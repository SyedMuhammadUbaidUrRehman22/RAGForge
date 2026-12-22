# RAGForge

[![Architecture diagram of syedmuhammadubaidurrehman22/ragforge](https://gitdiagram.com/syedmuhammadubaidurrehman22/ragforge/diagram.png)](https://gitdiagram.com/syedmuhammadubaidurrehman22/ragforge?utm_source=readme&utm_medium=picture)
RAGForge is a production-oriented data infrastructure platform for continuously
ingesting, versioning, processing, embedding, indexing, evaluating, and serving
heterogeneous knowledge for RAG systems.

See [RAGForge_Blueprint.md](RAGForge_Blueprint.md) for the project blueprint and
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the delivery plan.

To see it work, start the services and run the [showcase](docs/showcase.md). It ingests a
corpus, changes 2% of it, migrates to another embedding model and back, kills a worker,
recovers, and checks every claim it makes. It cleans up after itself:

```powershell
docker compose --profile streaming up -d --wait
uv run ragforge demo run
```

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Engineering baseline: settings, contracts, logging, metrics, CI | Done |
| M1 | Idempotent ingestion into Bronze | Done |
| M2 | Parsing, normalization, and data quality into Silver | Done |
| M3 | Versioned chunking into Gold | Done |
| M4 | Incremental embeddings and vector indexing | Done |
| M5 | BM25, vector, hybrid retrieval, reranking, and retrieval evaluation | Done |
| M6 | Dagster orchestration, resumable backfills, run history, and reconciliation | Done |
| M7 | Traces, metrics, dashboards, alerts, and runbooks | Done |
| M8 | Event-driven processing: outbox, idempotent consumers, retries, and dead letters | Done |
| M9 | Iceberg lakehouse: time travel to evaluated corpora, schema evolution, dbt validation, maintenance | Done |
| M10 | Embedding model migration with evidence and rollback, verifiable lineage, and a scripted showcase | Done |

On 2026-12-22, Ruff and strict mypy (94 source files) passed, along with 359 unit, 184
integration, and 2 end-to-end tests, run locally against PostgreSQL 17, MinIO, Qdrant
1.15.4, and Redpanda v26.2.8. promtool validated the alert rules.
[DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) records what each milestone was verified against.

## Development environment

The repository uses Python 3.12, uv, Docker Compose, PostgreSQL, MinIO, and
Qdrant. The `documents` extra provides the M2 parsers; the `orchestration` extra
provides Dagster (M6); the `observability` extra provides OTLP trace export and
SQL statement spans (M7); the `streaming` extra provides the Kafka client (M8); the
`lakehouse` extra provides PyIceberg, DuckDB, and dbt (M9).

## Clean checkout

From PowerShell:

```powershell
Copy-Item .env.example .env
uv sync --extra dev --extra documents --extra orchestration --extra observability --extra streaming --extra lakehouse --locked
docker compose up -d --wait
uv run alembic upgrade head
uv run ruff format --check src tests migrations
uv run ruff check src tests migrations
uv run mypy
uv run pytest tests/unit
$env:RAGFORGE_TEST_DATABASE_URL = "postgresql+psycopg://ragforge:ragforge_dev@localhost:5432/ragforge"
$env:RAGFORGE_TEST_MINIO_ENDPOINT = "localhost:9000"
$env:RAGFORGE_TEST_QDRANT_URL = "http://localhost:6333"
uv run pytest tests/integration
```

Two integration tests and the end-to-end test also need Redpanda, and are skipped without
it:

```powershell
docker compose --profile streaming up -d --wait
$env:RAGFORGE_TEST_KAFKA_BOOTSTRAP = "localhost:19092"
uv run pytest tests/e2e
```

The migration command is safe to run again after the database reaches the
current revision. Stop local services with `docker compose down`; named volumes
remain intact.

To use the existing project-local environment instead:

```powershell
.\.venv\Scripts\Activate.ps1
ragforge version
```

Install or restore the development dependency group with the project-local uv
binary:

```powershell
.\.tools\uv\uv.exe sync --extra dev --extra documents --extra orchestration --extra observability --extra streaming --extra lakehouse --locked
```

Use `uv.lock` for reproducible development and CI installations. See
[docs/architecture.md](docs/architecture.md), [docs/contracts.md](docs/contracts.md),
and [docs/adrs](docs/adrs) for the M0 design baseline.

## M1 ingestion

After starting PostgreSQL and MinIO and applying `uv run alembic upgrade head`:

```powershell
uv run ragforge ingest .\README.md
uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to upload documents and inspect their versions.
See [docs/ingestion.md](docs/ingestion.md) for identity, retry, deletion, and test behavior.

## M2 parsing and normalization

Normalize a document's current version into a Silver artifact, or quarantine it:

```powershell
uv run ragforge reprocess <document-uuid>
uv run ragforge reprocess <document-uuid> --parser text@1
curl.exe -X POST http://127.0.0.1:8000/documents/<document-uuid>/reprocess
```

Repeating a request does no new work; a different parser or rule configuration
creates a parallel record. See [docs/normalization.md](docs/normalization.md) for
parsers, the canonical text form, validation rules, quarantine, and retries.

## M3 versioned chunking

Cut a Silver artifact into a Gold chunk set, or quarantine it. `ragforge reprocess`
prints the `normalization_id` to pass. The default is `recursive@1` with 256 tokens
and an overlap of 32:

```powershell
uv run ragforge chunk <normalization-uuid>
uv run ragforge chunk <normalization-uuid> --chunker sentence --chunk-size 512 --overlap 64
uv run ragforge chunkers
curl.exe -X POST http://127.0.0.1:8000/normalizations/<normalization-uuid>/chunk
```

Every chunk is an exact slice of the Silver text, stored in PostgreSQL with its
offsets, token count, and SHA-256. Repeating a request returns `unchanged` without
reading or writing anything. A different chunker, size, overlap, or rule set
creates a parallel chunk set and leaves existing ones untouched.

`ragforge benchmark-chunking` compares the chunkers without storage. On 15
documents (6,627 tokens) at the default size, `recursive@1` ended 92.9% of chunks
within a document at a paragraph break and none inside a word. `fixed@1` ended
56.0% inside a word. The cost is 43 chunks instead of 40. See
[docs/chunking.md](docs/chunking.md) for the chunkers, identity, validation rules,
APIs, and full benchmark results, and
[ADR-010](docs/adrs/010-versioned-chunk-sets.md) for the storage decision.

## M4 incremental embeddings and vector indexing

Embed a chunk set (`ragforge chunk` prints the `chunk_set_id`), then write the
vectors to Qdrant:

```powershell
uv run ragforge embed <chunk-set-uuid>
uv run ragforge index <embedding-set-uuid>
uv run ragforge embedders
curl.exe -X POST http://127.0.0.1:8000/chunk-sets/<chunk-set-uuid>/embed
```

Vectors are stored once per model and chunk text digest, so only text that has
never been embedded by that model is sent to it. After one sentence of a 15-chunk
document changed, its new version needed 1 new vector. Chunks longer than the
model's input limit are quarantined instead of truncated, and vectors must have
the right dimension, be finite, and have unit length. The default model,
`hashing@1`, is deterministic and needs no download. Pinned Sentence
Transformers models can be declared in settings (`ml` extra). Qdrant holds one
collection per model and is rebuilt from PostgreSQL. Re-indexing writes only
missing points. See [docs/embeddings.md](docs/embeddings.md) and
[ADR-011](docs/adrs/011-content-addressed-embeddings.md).

## M5 retrieval and retrieval evaluation

Build every stage for a set of files, then query them:

```powershell
uv run ragforge build README.md RAGForge_Blueprint.md docs
uv run ragforge retrieve "is Qdrant the source of truth" --reranker proximity
uv run ragforge retrieve "exponential backoff" --method bm25 --json
uv run ragforge evaluate-retrieval examples/retrieval/ragforge-docs.jsonl --k 10
curl.exe -X POST http://127.0.0.1:8000/retrieve -H "Content-Type: application/json" -d '{\"query\": \"backoff\"}'
```

Retrieval searches the current version of every active document. The methods are
BM25 over a content-addressed lexical index in PostgreSQL, vector search in
Qdrant, or a hybrid fused with reciprocal rank fusion, optionally reranked.
Every query records its configuration fingerprint, a corpus digest, and its
ranked hits.

On 32 labelled questions over this repository's documentation (K = 10):

| Configuration | R@10 | MRR | nDCG@10 |
| --- | ---: | ---: | ---: |
| bm25 | 0.875 | 0.577 | 0.647 |
| vector (`hashing@1`) | 0.547 | 0.305 | 0.337 |
| hybrid | 0.812 | 0.515 | 0.568 |
| hybrid + `proximity@1` | 0.844 | 0.597 | 0.636 |

The default embedding model hashes word features, so these results compare
lexical signals; real embedding models could not be downloaded here. See
[docs/retrieval.md](docs/retrieval.md) and
[ADR-012](docs/adrs/012-recorded-retrieval.md).

## M6 orchestration and recovery

Run every stage as partitioned Dagster assets, or resume and backfill from the CLI
and API without Dagster:

```powershell
uv run dagster dev -m ragforge.orchestration.definitions
uv run ragforge status <document-uuid>
uv run ragforge backfill --date 2026-12-18
uv run ragforge failures
uv run ragforge reconcile --repair
curl.exe http://127.0.0.1:8000/pipeline/failures
```

Each stage checks a metadata-only checkpoint first, so a failed document resumes
at the failed stage, and a repeated backfill records no new runs. Every run
records its stage, input, and document in PostgreSQL; `/pipeline/failures` lists
inputs whose latest run failed, with attempt counts and first and last failure
times. Reconciliation compares PostgreSQL with MinIO, the lexical index, and
Qdrant, reports drift, and with `--repair` rebuilds what is derived: missing,
altered, or stale points, a dropped collection, lost Silver artifacts, missing
postings, and runs abandoned by a crash. Its `garbage` check deletes the sets,
vectors, and postings that only deleted documents and superseded versions use,
after a 7-day retention period ([ADR-015](docs/adrs/015-garbage-collection.md)). See
[docs/orchestration.md](docs/orchestration.md) and
[ADR-013](docs/adrs/013-checkpointed-orchestration.md).

## M7 observability

Start Prometheus, Alertmanager, Grafana, and Jaeger, then run the API with trace
export:

```powershell
$env:GRAFANA_ADMIN_PASSWORD = "<choose one>"
docker compose --profile observability up -d --wait
$env:RAGFORGE_SERVICE_NAME = "ragforge-api"
$env:RAGFORGE_OTLP_ENDPOINT = "http://localhost:4318"
uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000
curl.exe -i -X POST http://127.0.0.1:8000/documents -F "file=@README.md"
```

Every response carries an `X-Correlation-ID`. Without its dashes, the same value
is the trace ID: open `http://localhost:16686/trace/<hex>` in Jaeger. The trace
covers the request, its stages, and the SQL, object-store, vector-index, and
model calls below them. When Dagster processes the upload, its steps join the
same trace.

`GET /metrics` exports HTTP, SQL, storage, and model metrics, plus pipeline
state read from PostgreSQL at scrape time: throughput, failures, retries,
quarantine volume, backlog, stalled runs, and storage growth. That state
includes work done by Dagster and the CLI.

Grafana (http://localhost:3001) has two provisioned dashboards. Prometheus has
14 alert rules, each linked to a runbook in [docs/runbooks](docs/runbooks/README.md).
Test the rules with promtool:

```powershell
docker run --rm -v "${PWD}/infrastructure/prometheus:/etc/prometheus:ro" --entrypoint promtool prom/prometheus:v3.17.0 test rules /etc/prometheus/tests/alerts.test.yml
```

See [docs/observability.md](docs/observability.md) and
[ADR-014](docs/adrs/014-correlated-telemetry.md).

## M8 event-driven processing

Let documents flow through every stage as they arrive, without a command or a
schedule. This is optional, and off by default:

```powershell
docker compose --profile streaming up -d --wait
$env:RAGFORGE_EVENTS_ENABLED = "true"
uv run ragforge events relay
```

In a second terminal:

```powershell
$env:RAGFORGE_EVENTS_ENABLED = "true"
uv run ragforge events work
```

In a third:

```powershell
$env:RAGFORGE_EVENTS_ENABLED = "true"
uv run ragforge ingest .\README.md
uv run ragforge status <document-uuid>
uv run ragforge events status
```

Each stage commits its event in the same transaction as its result, and a relay
publishes it to Redpanda. One consumer group per stage runs the same checkpointed
services as the batch path, always for the document's current version. Duplicate and
out-of-order events change nothing, and a killed consumer resumes without lost or
duplicated output. Transient failures are retried with backoff. Events that keep
failing become dead letters with their full failure context:

```powershell
uv run ragforge events dead-letters
uv run ragforge events replay --consumer embedding
```

See [docs/events.md](docs/events.md) and
[ADR-016](docs/adrs/016-transactional-outbox.md).

## M9 lakehouse

Export the pipeline's results to Iceberg tables on MinIO, and query them with DuckDB.
This is optional too, and nothing in the pipeline reads it:

```powershell
uv run ragforge lakehouse sync
uv run ragforge lakehouse query "SELECT stage, count(*) AS runs FROM pipeline_facts GROUP BY 1"
uv run ragforge lakehouse validate
```

PostgreSQL stays the control plane: data flows one way, and a commit row in PostgreSQL
decides which Iceberg snapshots belong together, so an interrupted sync loses and
duplicates nothing. Each recorded evaluation is pinned to the snapshots whose corpus has the
digest it measured. Its corpus can then be read again after the documents have changed:

```powershell
uv run ragforge evaluate-retrieval examples/retrieval/ragforge-docs.jsonl
uv run ragforge lakehouse sync
uv run ragforge lakehouse pins
uv run ragforge lakehouse corpus <evaluation-uuid> --output corpus.jsonl
```

`evolve` and `backfill` change table schemas without a reset, and `maintain` compacts
files and expires old snapshots. See [docs/lakehouse.md](docs/lakehouse.md) and
[ADR-017](docs/adrs/017-one-way-lakehouse.md).

## M10 model migration, lineage, and showcase

Replace the embedding model that serves without touching its index, and only with evidence:

```powershell
uv run ragforge models list
uv run ragforge models migrate subword-hashing
uv run ragforge models build
uv run ragforge models evaluate examples/retrieval/ragforge-docs.jsonl
uv run ragforge models promote --note "report passed"
uv run ragforge models rollback --note "going back"
```

The candidate gets vectors and a Qdrant collection of its own. `evaluate` measures both models on
the same questions, corpus, and retrieval configurations and stores the report. PostgreSQL refuses
a promotion without a report that passed. A promotion or rollback takes effect for the next query
of every process, without a restart. See [docs/model-migration.md](docs/model-migration.md) and
[ADR-018](docs/adrs/018-evidence-based-model-promotion.md).

Trace any hit back to the original bytes. `--verify` proves each step from the stored data, for
example by parsing the original again:

```powershell
uv run ragforge retrieve "exponential backoff" --json
uv run ragforge lineage <retrieval-run-uuid> --rank 1 --verify
curl.exe "http://127.0.0.1:8000/retrieval-runs/<retrieval-run-uuid>/hits/1/lineage?verify=true"
```

See [docs/lineage.md](docs/lineage.md). The showcase, its deterministic corpus, and the load
generator are described in [docs/showcase.md](docs/showcase.md):

```powershell
uv run ragforge demo run --documents 200
uv run ragforge demo corpus .\data\corpus --documents 1000
uv run ragforge demo load --url http://localhost:8000 --upload .\data\corpus --questions .\data\corpus\questions.jsonl
```
