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
```

Each stage records a pipeline run and one row per attempt. Bronze objects are
keyed by content hash; Silver objects by `normalization_id`, which derives from
the version and configuration fingerprint (ADR-009). A chunk set derives from a
Silver artifact and its chunking configuration fingerprint, and its chunks are
exact slices of the Silver text (ADR-010). Lineage edges connect each document
version to its Silver records and each Silver record to its chunk sets. See
[ingestion.md](ingestion.md), [normalization.md](normalization.md), and
[chunking.md](chunking.md).
