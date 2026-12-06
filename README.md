# RAGForge

RAGForge is a production-oriented data infrastructure platform for continuously
ingesting, versioning, processing, embedding, indexing, evaluating, and serving
heterogeneous knowledge for RAG systems.

See [RAGForge_Blueprint.md](RAGForge_Blueprint.md) for the project blueprint and
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the delivery plan.

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Engineering baseline: settings, contracts, logging, metrics, CI | Done |
| M1 | Idempotent ingestion into Bronze | Done |
| M2 | Parsing, normalization, and data quality into Silver | Done |
| M3 | Versioned chunking into Gold | Done |
| M4 | Incremental embeddings and vector indexing | Done |
| M5 | BM25, vector, hybrid retrieval, reranking, and retrieval evaluation | Done |

On 2026-12-06, Ruff and strict mypy (52 source files) passed, along with 135 unit
tests and 60 integration tests run locally against PostgreSQL 17, an S3-compatible
object store, and Qdrant 1.15.4.
[DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) records what each milestone was verified against.

## Development environment

The repository uses Python 3.12, uv, Docker Compose, PostgreSQL, MinIO, and
Qdrant. The `documents` extra provides the M2 parsers.

## Clean checkout

From PowerShell:

```powershell
Copy-Item .env.example .env
uv sync --extra dev --extra documents --locked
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
.\.tools\uv\uv.exe sync --extra dev --extra documents --locked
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
