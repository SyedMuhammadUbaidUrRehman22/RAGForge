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
```

## Containers

```mermaid
flowchart LR
    CLI[CLI and local API] --> Pipeline[Typed synchronous pipeline]
    Pipeline --> PG[(PostgreSQL control plane)]
    Pipeline --> Object[(MinIO immutable artifacts)]
    Pipeline --> Vector[(Qdrant rebuildable index)]
    Pipeline --> Telemetry[Structured logs and Prometheus metrics]
```

PostgreSQL owns lifecycle and lineage metadata. MinIO owns immutable bytes and
derived artifacts. Qdrant is an index that can be rebuilt from authoritative
state. Pipeline calls stay synchronous; orchestration and events come later.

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
