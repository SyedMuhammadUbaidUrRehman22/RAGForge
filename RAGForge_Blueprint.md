# RAG Data Infrastructure — Master Development Blueprint

**Project name:** `RAGForge`  
**Type:** Advanced Data Engineering / AI Infrastructure  
**Primary focus:** Data Engineering  
**Secondary focus:** AI/ML Infrastructure  
**Target:** Production-style portfolio project

**Core thesis:**

> Build a versioned, observable, incremental data platform that continuously turns heterogeneous documents into production-ready retrieval data for RAG systems.

---

## 1. Project Objective

Build an end-to-end platform capable of:

```text
Raw Sources
    ↓
Ingestion
    ↓
Raw Document Lake
    ↓
Parsing & Normalization
    ↓
Document Versioning
    ↓
Deduplication
    ↓
Chunking
    ↓
Embedding Generation
    ↓
Vector + Metadata Storage
    ↓
Hybrid Retrieval
    ↓
Evaluation
    ↓
Observability
```

The system must support **incremental processing**, **reprocessing**, **versioning**, **failure recovery**, and **data lineage**.

The goal is **not** to build the smartest chatbot.

The goal is to build the infrastructure that a serious RAG application would depend upon.

---

## 2. Core Engineering Principles

The system should be designed around:

### Idempotency

Running the same ingestion job twice must not create duplicate data.

### Reproducibility

You should be able to determine exactly:

```text
Document
→ Document Version
→ Chunk
→ Chunking Configuration
→ Embedding Model
→ Embedding
→ Retrieval Result
→ Answer
```

### Incremental Processing

A 1-million-document corpus should not need to be completely reprocessed because one document changed.

### Version Everything

Version:

- documents
- parsers
- chunking strategies
- embedding models
- metadata schemas
- retrieval configurations

### Observable Pipelines

Every pipeline should produce:

- metrics
- structured logs
- errors
- processing duration
- records processed
- records rejected
- retry information

---

## 3. Initial Technology Stack

Don't use 20 technologies just to make the README impressive.

### Core

| Component              | Technology                               |
| ----------------------- | ----------------------------------------- |
| Language                | Python                                    |
| API                     | FastAPI                                   |
| Workflow orchestration  | Dagster                                   |
| Streaming               | Redpanda/Kafka                            |
| Object storage          | MinIO/S3                                  |
| Table format            | Apache Iceberg                            |
| Query engine            | DuckDB initially → Trino                  |
| Metadata DB             | PostgreSQL                                |
| Vector DB               | Qdrant                                    |
| Transformation          | dbt                                       |
| Validation              | Pydantic + custom data-quality framework  |
| Embeddings              | Sentence Transformers initially           |
| Retrieval               | BM25 + vector search                      |
| Containers              | Docker Compose                            |
| Testing                 | pytest                                    |
| Observability           | OpenTelemetry + Prometheus + Grafana      |
| CI/CD                   | GitHub Actions                            |

**Important:** don't deploy everything on day one.

Start locally with:

```text
Python
PostgreSQL
MinIO
Qdrant
DuckDB
Dagster
```

Then introduce Kafka/Redpanda, Iceberg and Trino as the architecture matures.

---

## 4. Data Sources

The platform should ingest multiple source types.

### Phase 1

```text
Markdown
HTML
PDF
TXT
```

### Phase 2

```text
GitHub repositories
REST APIs
Web pages
```

### Phase 3

Streaming/event-driven sources:

```text
DocumentCreated
DocumentUpdated
DocumentDeleted
```

Example event:

```json
{
  "event_id": "evt_123",
  "event_type": "document.updated",
  "source": "github",
  "document_id": "repo123/readme.md",
  "timestamp": "2026-09-06T12:00:00Z"
}
```

---

## 5. Storage Architecture

Use a **Bronze → Silver → Gold** architecture.

```text
                    ┌──────────────┐
                    │   Sources    │
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │    BRONZE    │
                    │ Raw Documents│
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │    SILVER    │
                    │ Normalized   │
                    │ Documents    │
                    └──────┬───────┘
                           ↓
                    ┌──────────────┐
                    │     GOLD     │
                    │ Chunks       │
                    │ Embeddings   │
                    │ Retrieval    │
                    └──────────────┘
```

---

## 6. Bronze Layer

Store the **original source material without destructive transformation**.

Example:

```text
bronze/
  github/
    repo_a/
      2026-09-06/
        README.md
        metadata.json

  web/
    example.com/
      2026-09-06/
        document.html

  pdf/
    document_001/
      2026-09-06/
        original.pdf
```

Metadata:

```json
{
  "document_id": "...",
  "source": "github",
  "source_uri": "...",
  "ingested_at": "...",
  "content_hash": "...",
  "mime_type": "text/markdown",
  "size_bytes": 12345
}
```

---

## 7. Document Identity

This is an important engineering problem.

A document should have a **stable identity** independent of its content version.

For example:

```text
document_id
    ↓
doc_123

version 1
    ↓
hash = abc123

version 2
    ↓
hash = def456
```

Database concept:

```text
documents
----------------
document_id
source
source_uri
created_at
current_version
```

```text
document_versions
-----------------------
version_id
document_id
content_hash
content_location
parser_version
created_at
```

---

## 8. Deduplication

Use content hashing.

```text
raw content
    ↓
SHA-256
    ↓
content_hash
```

If:

```text
hash(existing) == hash(incoming)
```

then:

```text
SKIP
```

No unnecessary downstream processing.

---

## 9. Parsing Pipeline

Raw document:

```text
PDF / HTML / Markdown
        ↓
Parser
        ↓
NormalizedDocument
```

Define a canonical representation:

```python
NormalizedDocument(
    document_id,
    version_id,
    title,
    text,
    source,
    metadata,
    language,
    created_at
)
```

Every downstream system consumes this canonical representation.

This prevents your chunking system from caring whether the source was a PDF or GitHub repository.

---

## 10. Data Quality Framework

Every pipeline stage should have quality checks.

### Document checks

```text
✓ valid encoding
✓ non-empty content
✓ valid document ID
✓ valid source
✓ content hash exists
✓ metadata schema valid
```

### Chunk checks

```text
✓ chunk isn't empty
✓ token count within bounds
✓ chunk belongs to valid document version
✓ chunk index unique
```

### Embedding checks

```text
✓ vector dimension correct
✓ no NaN
✓ no infinity
✓ embedding model version recorded
```

Bad records should enter:

```text
quarantine/
```

rather than silently disappearing.

---

## 11. Chunking Engine

Don't hard-code one chunking algorithm.

Create an interface:

```text
Chunker
 ├── FixedTokenChunker
 ├── SentenceChunker
 ├── RecursiveChunker
 └── SemanticChunker
```

Configuration:

```yaml
chunking:
  strategy: recursive
  chunk_size: 512
  overlap: 64
```

Record the configuration used.

For example:

```text
chunking_version = recursive-v2
```

This becomes critical when evaluating different chunking strategies.

---

## 12. Chunk Data Model

Something like:

```text
chunks
---------------------
chunk_id
document_id
version_id
chunk_index
text
token_count
start_offset
end_offset
chunker_version
created_at
```

The offsets allow you to trace a chunk back to its source.

---

## 13. Embedding Pipeline

Architecture:

```text
New chunks
    ↓
Check embedding registry
    ↓
Already embedded?
   / \
 yes  no
 ↓     ↓
skip  generate
       ↓
    validate
       ↓
    persist
```

Never blindly regenerate everything.

---

## 14. Embedding Registry

Maintain something like:

```text
embedding_models
------------------------
model_id
model_name
provider
dimension
version
created_at
```

Example:

```text
e5-small-v2
dimension = 384
```

Then:

```text
chunk_id
embedding_model_id
vector
created_at
```

This enables **embedding migrations**.

---

## 15. Major Advanced Feature: Embedding Migration

This should be one of the project's showcase features.

Suppose:

```text
Model A
384 dimensions
```

becomes:

```text
Model B
768 dimensions
```

Don't destroy Model A.

Run:

```text
             ┌───────────────┐
             │ Existing Data │
             └───────┬───────┘
                     ↓
             ┌───────────────┐
             │ Re-embedding  │
             └───────┬───────┘
                     ↓
              Model B vectors
                     ↓
              Evaluation
                /       \
              worse     better
                        ↓
                     promote
```

You can then compare retrieval quality between models.

---

## 16. Vector Storage

Qdrant:

```text
collection:
    documents_v1

payload:
    document_id
    version_id
    chunk_id
    source
    title
    metadata
```

Vector:

```text
[0.023, -0.183, ...]
```

But **Qdrant should not be your source of truth**.

Your authoritative data remains in the lake/metadata database.

Vector DB = retrieval index.

---

## 17. Hybrid Retrieval

Implement:

```text
Query
 ↓
 ├───────────────┐
 ↓               ↓
BM25           Vector
 ↓               ↓
 └───────┬───────┘
         ↓
    Fusion/RRF
         ↓
     Reranking
         ↓
      Results
```

This is considerably more realistic than vector search alone.

---

## 18. Retrieval Evaluation

Create a benchmark dataset:

```json
{
  "question": "...",
  "relevant_document_ids": ["doc123"],
  "relevant_chunk_ids": ["chunk456"]
}
```

Measure:

```text
Recall@K
Precision@K
MRR
nDCG
```

Compare:

```text
BM25
Vector
Hybrid
Hybrid + Reranker
```

Now the project has an actual **experimental data-engineering/ML evaluation component**.

---

## 19. RAG Query Pipeline

Eventually:

```text
User Query
    ↓
Query normalization
    ↓
Hybrid retrieval
    ↓
Reranking
    ↓
Context assembly
    ↓
LLM
    ↓
Answer + citations
```

But this remains a **consumer of your infrastructure**, not the main project.

---

## 20. Event-Driven Architecture

Introduce Redpanda/Kafka.

Topics:

```text
documents.raw
documents.normalized
documents.chunked
embeddings.requested
embeddings.completed
documents.failed
```

Example:

```text
Document Updated
       ↓
documents.updated
       ↓
Parser
       ↓
documents.normalized
       ↓
Chunker
       ↓
documents.chunked
       ↓
Embedding Worker
       ↓
embeddings.completed
```

This allows independently scalable processing stages.

---

## 21. Failure Handling

Failures should be first-class.

Example:

```text
PDF
 ↓
Parser
 ↓
ERROR
 ↓
retry #1
 ↓
ERROR
 ↓
retry #2
 ↓
ERROR
 ↓
dead-letter queue
```

Track:

```text
attempt_count
first_failed_at
last_failed_at
error_type
error_message
```

Never silently swallow failures.

---

## 22. Pipeline Observability

Grafana dashboard should show:

```text
Documents ingested
Documents/minute
Processing latency
Failed documents
Retry rate
Chunks generated
Embedding throughput
Embedding failures
Queue depth
Storage usage
```

Example:

```text
Documents
██████████████████  182,421

Chunks
██████████████████████  1,482,932

Embedding success
98.7%

Failed documents
1.3%
```

---

## 23. Data Lineage

One of the strongest features.

You should be able to ask:

> Where did this answer come from?

And trace:

```text
Answer
 ↓
Retrieved Chunk
 ↓
Embedding
 ↓
Chunk Version
 ↓
Document Version
 ↓
Original Document
 ↓
Original Source
```

Store lineage explicitly.

---

## 24. API

FastAPI endpoints:

```text
POST /documents
GET  /documents/{id}
GET  /documents/{id}/versions
POST /documents/{id}/reprocess

POST /search
POST /retrieve

GET /pipeline/runs/{id}
GET /pipeline/failures

GET /models/embeddings
POST /models/embeddings/migrate

GET /health
GET /metrics
```

---

## 25. Repository Structure

```text
ragforge/
│
├── apps/
│   ├── api/
│   └── workers/
│
├── ingestion/
│   ├── sources/
│   │   ├── github.py
│   │   ├── web.py
│   │   └── filesystem.py
│   └── events/
│
├── processing/
│   ├── parsing/
│   ├── normalization/
│   ├── chunking/
│   └── validation/
│
├── embeddings/
│   ├── models/
│   ├── generator.py
│   ├── registry.py
│   └── migration.py
│
├── retrieval/
│   ├── bm25.py
│   ├── vector.py
│   ├── hybrid.py
│   └── reranking.py
│
├── storage/
│   ├── postgres/
│   ├── iceberg/
│   └── qdrant/
│
├── orchestration/
│   └── dagster/
│
├── observability/
│   ├── metrics/
│   └── tracing/
│
├── evaluation/
│   ├── datasets/
│   ├── metrics.py
│   └── benchmarks.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│
├── infrastructure/
│   ├── docker/
│   ├── kafka/
│   ├── postgres/
│   ├── qdrant/
│   └── grafana/
│
├── docs/
│
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── DEVELOPMENT_LOG.md
```

---

## 26. Development Stages

Don't attempt the entire architecture immediately.

### Stage 0 — Architecture

Produce:

- requirements
- architecture
- ADRs
- data contracts
- schemas
- repository structure

**No implementation.**

---

### Stage 1 — Document Ingestion

Build:

```text
Filesystem → Bronze → PostgreSQL metadata
```

Implement:

- document identity
- hashing
- metadata
- idempotency
- tests

---

### Stage 2 — Parsing + Normalization

```text
Bronze
 ↓
Parser
 ↓
Normalized documents
```

Add:

- PDF
- HTML
- Markdown
- validation
- quarantine

---

### Stage 3 — Chunking

Implement the pluggable chunking framework.

Benchmark:

```text
fixed
sentence
recursive
semantic
```

---

### Stage 4 — Embeddings

Add:

```text
Embedding registry
Embedding generation
Vector validation
Qdrant
```

---

### Stage 5 — Retrieval

Implement:

```text
BM25
Vector
Hybrid
Reranking
```

Then create an evaluation benchmark.

---

### Stage 6 — Orchestration

Introduce Dagster.

Pipelines:

```text
ingestion_job
normalization_job
chunking_job
embedding_job
indexing_job
```

---

### Stage 7 — Event-Driven Processing

Introduce Redpanda/Kafka.

Convert:

```text
batch-only
```

into:

```text
event-driven + batch
```

---

### Stage 8 — Lakehouse

Introduce:

```text
MinIO
Iceberg
DuckDB
Trino
```

Move large-scale analytical data away from PostgreSQL.

PostgreSQL remains metadata/control-plane storage.

---

### Stage 9 — Observability

Add:

```text
Prometheus
Grafana
OpenTelemetry
```

Track the entire pipeline.

---

### Stage 10 — Advanced Features

Implement:

- Document versioning
- Embedding migration
- Backfills
- Replay
- Data lineage
- Failure recovery
- Schema evolution
- Retrieval evaluation

---

## 27. The Killer Demo

Your final demonstration shouldn't be:

> "Here is my RAG chatbot."

Instead show this:

### Scenario

Upload:

```text
100,000 documents
```

System:

```text
100k documents
 ↓
1.2M chunks
 ↓
1.2M embeddings
 ↓
Qdrant
```

Then modify:

```text
2,000 documents
```

The system detects:

```text
98,000 unchanged → SKIP
2,000 changed → reprocess
```

Then release:

```text
Embedding Model v2
```

System performs:

```text
incremental re-embedding
        ↓
benchmark v1 vs v2
        ↓
retrieval metrics
        ↓
promotion
```

Then intentionally kill an embedding worker.

Show:

```text
worker failure
 ↓
retry
 ↓
DLQ
 ↓
worker recovery
 ↓
replay
 ↓
pipeline reconciled
```

**That is the portfolio story.**

It demonstrates that you understand **data platforms, distributed processing, reliability, ML infrastructure, and RAG**, rather than simply knowing how to call an embeddings API.

---

## 28. Definition of Done

The project should not be considered complete merely because:

> "RAG answers questions."

The actual completion criteria should be:

- [ ] Idempotent ingestion
- [ ] Document versioning
- [ ] Content deduplication
- [ ] Multiple source connectors
- [ ] Canonical document schema
- [ ] Data-quality validation
- [ ] Quarantine/DLQ
- [ ] Pluggable chunking
- [ ] Chunk versioning
- [ ] Embedding registry
- [ ] Incremental embedding
- [ ] Embedding migration
- [ ] Vector indexing
- [ ] BM25 retrieval
- [ ] Vector retrieval
- [ ] Hybrid retrieval
- [ ] Retrieval evaluation
- [ ] Data lineage
- [ ] Backfill support
- [ ] Event-driven processing
- [ ] Workflow orchestration
- [ ] Observability
- [ ] Automated tests
- [ ] CI/CD
- [ ] Dockerized local environment
- [ ] Architecture documentation
- [ ] ADRs
- [ ] Development log

---

## The Key Distinction

Deliberately **avoid making the LLM the centerpiece**.

Your README should essentially communicate:

> **RAGForge is a production-oriented data infrastructure platform for continuously ingesting, versioning, processing, embedding, indexing, evaluating, and serving heterogeneous knowledge for RAG systems.**

That positioning makes it a **Data Engineering project with modern AI infrastructure**, rather than an AI project with some ETL attached.
