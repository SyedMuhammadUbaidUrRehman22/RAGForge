# M0 Architecture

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
    CLI[CLI / future API] --> Pipeline[Typed synchronous pipeline]
    Pipeline --> PG[(PostgreSQL control plane)]
    Pipeline --> Object[(MinIO immutable artifacts)]
    Pipeline --> Vector[(Qdrant rebuildable index)]
    Pipeline --> Telemetry[Structured logs and Prometheus metrics]
```

PostgreSQL owns lifecycle and lineage metadata. MinIO owns immutable bytes and
derived artifacts. Qdrant is an index that can be rebuilt from authoritative
state. M0 keeps pipeline calls synchronous; orchestration and events come later.
