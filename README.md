# RAGForge

RAGForge is a production-oriented data infrastructure platform for continuously
ingesting, versioning, processing, embedding, indexing, evaluating, and serving
heterogeneous knowledge for RAG systems.

See [RAGForge_Blueprint.md](RAGForge_Blueprint.md) for the project blueprint and
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for the delivery plan.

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
