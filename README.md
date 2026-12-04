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
| M4 | Incremental embeddings and vector indexing | Next |

On 2026-12-04, Ruff and strict mypy (38 source files) passed, along with 114 unit
tests and 34 integration tests run locally against PostgreSQL 17 and MinIO.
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
