# Architecture

## System context

```mermaid
flowchart LR
    Operator --> RAGForge
    Sources --> RAGForge
    RAGForge --> Consumers[RAG applications and evaluators]
    RAGForge --> PostgreSQL
    RAGForge --> MinIO
    RAGForge --> Qdrant
    RAGForge -->|optional| Redpanda
    RAGForge -->|optional| Lakehouse[Iceberg tables on MinIO]
    Lakehouse --> Analysts[DuckDB and dbt]
```

## Containers

```mermaid
flowchart LR
    Dagster[Dagster assets, sensor, schedules] --> Pipeline[Checkpointed document pipeline]
    CLI[CLI and local API] --> Pipeline
    Workers[Event consumers, one group per stage] --> Pipeline
    Pipeline --> PG[(PostgreSQL control plane)]
    Pipeline --> Object[(MinIO immutable artifacts)]
    Pipeline --> Vector[(Qdrant rebuildable index)]
    PG -->|outbox| Relay[Relay]
    Relay --> Redpanda[(Redpanda topics)]
    Redpanda --> Workers
    PG -->|read-only export| Lake[(Iceberg tables on MinIO)]
    Object -->|Silver text| Lake
    Lake --> Duck[DuckDB queries and dbt tests]
    Pipeline --> Telemetry[Structured logs, traces, and metrics]
    Telemetry -->|OTLP| Jaeger[(Jaeger traces)]
    Prometheus[Prometheus and alert rules] -->|scrape /metrics| CLI
    Prometheus --> Alertmanager
    Grafana[Grafana dashboards] --> Prometheus
    Grafana --> Jaeger
    Reconciler[Reconciliation] --> PG
    Reconciler --> Object
    Reconciler --> Vector
```

PostgreSQL owns lifecycle and lineage metadata. MinIO owns immutable bytes and
derived artifacts. Qdrant is an index that can be rebuilt from authoritative
state. Stage calls stay synchronous. Dagster (M6) is an adapter over the same
Dagster-free pipeline the CLI and API call, and reconciliation repairs derived
state from authoritative state (ADR-013). Event consumers (M8) are a second adapter
over that pipeline. They are optional, and off by default (ADR-016).

A correlation ID is also the trace ID, so one ID names one trace across the API,
the CLI, and Dagster steps. The API's `/metrics` adds pipeline state read from
PostgreSQL at scrape time, so alerts see work done by every process (ADR-014,
[observability.md](observability.md)).

## Implemented stages

```mermaid
flowchart LR
    Source[File or upload] -->|ingestion| Bronze[(Bronze: original bytes)]
    Bronze -->|verify SHA-256, parse, normalize, validate| Decision{valid?}
    Decision -->|yes| Silver[(Silver: deterministic JSON artifact)]
    Decision -->|no| Quarantine[(quarantine_records)]
    Silver -->|verify SHA-256, tokenize, chunk, validate| ChunkDecision{valid?}
    ChunkDecision -->|yes| Gold[(Gold: chunk set and chunks in PostgreSQL)]
    ChunkDecision -->|no| Quarantine
    Gold -->|verify digest, reuse cached vectors, embed missing, validate| EmbedDecision{valid?}
    EmbedDecision -->|yes| Vectors[(embedding set and content-addressed vectors)]
    EmbedDecision -->|no| Quarantine
    Vectors -->|verify, upsert missing points| Index[(Qdrant: one collection per model)]
    Serving[(serving_models: latest promotion)] -->|which model| Retrieval
    Gold -->|verify digest, analyze new texts| Lexical[(lexical postings)]
    Query[Query] --> Retrieval{BM25 / vector / hybrid + rerank}
    Lexical --> Retrieval
    Index --> Retrieval
    Retrieval -->|ranked chunks| Runs[(retrieval_runs and hits)]
```

Each stage records a pipeline run and one row per attempt. Bronze objects are
keyed by content hash; Silver objects by `normalization_id`, which derives from
the version and configuration fingerprint (ADR-009). A chunk set derives from a
Silver artifact and its chunking configuration fingerprint, and its chunks are
exact slices of the Silver text (ADR-010). Vectors are stored once per model and
chunk text digest; an embedding set records which chunk set was embedded under
which model and rules, and Qdrant is rebuilt from it (ADR-011). Lineage edges
connect each document version to its Silver records, each Silver record to its
chunk sets, each chunk set to its embedding sets, and each embedding set to its
vector collection. See [ingestion.md](ingestion.md),
[normalization.md](normalization.md), [chunking.md](chunking.md), and
[embeddings.md](embeddings.md).

Retrieval reads Gold, never Qdrant alone. PostgreSQL defines the corpus, which
is the current version of every active document. BM25 scores content-addressed
postings, and vector search filters Qdrant on the corpus's chunk sets. Every
query is recorded with its configuration fingerprint and corpus digest (ADR-012,
[retrieval.md](retrieval.md)).

## Orchestration and recovery

`DocumentPipeline` runs a document's stages in dependency order: ingestion,
normalization, chunking, then lexical indexing and embedding side by side, then
indexing. Before each stage it reads a metadata-only checkpoint and calls the
stage only when the work is pending, so a resume or backfill does no repeated work
and records no runs for finished stages. A quarantine blocks only the stages that
depend on it.

Dagster partitions the document assets by document ID, follows the
`documents.updated_at` change feed with a sensor, and backfills by UTC day. Every
stage run records its subject (stage, input, document) in `pipeline_runs`, which
is the failure history the API serves. Reconciliation compares PostgreSQL with
MinIO, the lexical index, and Qdrant, and repairs drift by rebuilding derived
state. See [orchestration.md](orchestration.md).

## Event-driven processing

With `RAGFORGE_EVENTS_ENABLED`, ingestion and every stage write an event to
`event_outbox` in the transaction that records their result. A relay publishes the
outbox to Redpanda at least once. Each stage has a consumer group, which runs the
stage for the document's current version and records the outcome in
`event_deliveries` before it commits the offset. Duplicate, stale, and reordered
events therefore change nothing. Transient failures are retried on a topic of that
consumer, and events it gives up on are kept in `dead_letters` for selective replay.
PostgreSQL stays the only source of truth: losing the broker's data loses no
document, and a backfill finishes the work. See [events.md](events.md).

## Lakehouse

`ragforge lakehouse sync` copies finished records from PostgreSQL, and texts from Silver,
to seven Iceberg tables on MinIO. Data never flows back, and no stage reads the tables.
Iceberg commits single tables, so a row in `lakehouse_commits` names the snapshot of every
table that belongs together, and the export of a record is entered in the same
transaction. Readers go through a commit. A recorded evaluation is pinned to the commit
whose corpus has the digest it measured, so that corpus can be read again after the
documents changed. DuckDB and dbt query and validate the tables. See
[lakehouse.md](lakehouse.md) and [ADR-017](adrs/017-one-way-lakehouse.md).

## Model migration and lineage

The embedding model that serves is a decision recorded in PostgreSQL, not a setting of each
process. A migration embeds the corpus with a candidate into a collection of its own, compares
both models on the same questions and corpus, and is promoted only with a stored report that
passed. Promotion and rollback append a row to `serving_models`, which every process reads per
request. The incumbent's index is never written, so going back is immediate. See
[model-migration.md](model-migration.md) and
[ADR-018](adrs/018-evidence-based-model-promotion.md).

`ragforge lineage` follows a recorded hit back through index, embedding, chunk, and Silver
artifact to the original bytes, names the version of every transformation, and can prove each
step from the stored data ([lineage.md](lineage.md)). `ragforge demo run` demonstrates all of it,
failures included ([showcase.md](showcase.md)).
