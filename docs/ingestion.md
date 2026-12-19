# M1: Idempotent filesystem ingestion

Markdown, HTML, PDF, and TXT files are stored as original bytes in MinIO, with
version metadata in PostgreSQL. Parsing belongs to M2. Empty files can be retained
in Bronze; downstream validation decides whether their content is usable.

## Local setup

Use the clean-checkout commands in the README. If the manually created
`ragforge-postgres` container already owns port 5432, keep it running and use
`docker compose up -d --wait minio qdrant` instead of starting a second PostgreSQL
container. Apply `uv run alembic upgrade head` to add revision `0002` to that database.
No container or existing volume needs to be removed.

MinIO runs from a digest-pinned Chainguard build because the `minio/minio` image
was removed from Docker Hub; see `docker-compose.yml` and the development log.
Its first `docker compose up` replaces an older MinIO container and reuses the
existing `minio_data` volume.

```powershell
uv run ragforge ingest .\README.md
uv run ragforge delete <document-uuid>
uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000
```

The API is for local development and has no authentication. Keep it bound to
loopback. Local development credentials in `.env.example` are examples only.

## API

| Endpoint | Behavior |
| --- | --- |
| `POST /documents` | Multipart `file` upload; returns document/version/run/correlation IDs, outcome, byte count |
| `GET /documents/{id}` | Current version and lifecycle state |
| `GET /documents/{id}/versions` | All immutable content versions, ordered by creation |
| `DELETE /documents/{id}` | Soft deletion; retains original bytes and version history |
| `GET /health` | PostgreSQL schema and MinIO connectivity; unavailable dependencies return 503 |
| `GET /metrics` | Prometheus stage counters and duration histograms |

Example from PowerShell (use `curl.exe`, not the PowerShell `curl` alias):

```powershell
curl.exe -F "file=@README.md" http://127.0.0.1:8000/documents
```

An optional UUID `X-Correlation-ID` header is returned and persisted with the run.
Unknown document IDs return 404 and invalid upload names/types return 422.
The API accepts uploaded bytes, never a request to read a server-side path.

## Identity and atomicity

Filesystem paths are resolved before deriving the existing UUIDv5 document ID;
Windows paths are case-normalized. API uploads use `upload://local/<encoded filename>`.
The same upload filename identifies the same document in this single local
namespace. CLI and upload identities intentionally differ.

A bounded read loop hashes and snapshots the source into a temporary file before
upload, so the object matches the digest even if the source file subsequently
changes. The default document limit is 100 MiB. The HTTP multipart parser spools
uploads before this validation; add a request-body limit at a reverse proxy
before exposing the API beyond local use.

Each document uses a PostgreSQL transaction advisory lock across upload and metadata
commit. A new content hash creates one `bronze/<document UUID>/<SHA-256>` object and
one version. Identical requests create audit runs but skip object writes and new
versions. Returning to previously ingested bytes reuses the old version and makes
it current again. Ingesting a deleted document restores its active state.

The object upload precedes the metadata commit. Upload failure cannot advance the
current pointer. If the database transaction fails after upload, the object may
remain unreferenced; retry checks its hash metadata and size and reuses it. Objects
are never overwritten or eagerly removed by the ingestion service. Bucket writers
must use this service to preserve the immutable-object convention.

Run/attempt success and the current-version pointer commit in one transaction.
Failures are recorded separately. If the database is unavailable during failure
recording, the durable run remains `running` and an error is logged; the `runs`
reconciliation check later marks it failed as `AbandonedRun`
([orchestration.md](orchestration.md)). Concurrent different contents are
serialized; the last transaction to complete determines the current version.

## Verification

```powershell
$env:RAGFORGE_TEST_DATABASE_URL = "postgresql+psycopg://ragforge:ragforge_dev@localhost:5432/ragforge"
$env:RAGFORGE_TEST_MINIO_ENDPOINT = "localhost:9000"
uv run pytest tests/unit tests/integration
```

Tests create uniquely named schemas and buckets, apply migrations twice, and clean
up only those test resources. They cover repeated/changed/reverted content,
concurrent duplicates, upload and commit failures, retry reuse, size validation,
the CLI, and API upload/history/deletion/health/metrics.
