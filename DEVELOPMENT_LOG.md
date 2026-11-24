# Development Log

## 2026-09-08 - Docker and PostgreSQL validation

- Host: Microsoft Windows 10.0.26200.9278
- Docker Desktop: Docker Engine 29.7.2 (`a7dcaa6`), Compose v5.5.0
- Docker context: `desktop-linux`
- Server: Linux x86_64 on WSL2 (`6.18.33.2-microsoft-standard-WSL2`), 8 CPUs,
  5.672 GiB memory, overlayfs, cgroup v2
- PostgreSQL image: `postgres:17`
- Container: `ragforge-postgres`, running on host port `5432`
- Database/user: `ragforge` / `ragforge`
- Persistent volume: `ragforge_postgres_data`

The first multiline `docker run` attempt failed because PowerShell backticks were
entered in Command Prompt, where they are not line-continuation characters. The
equivalent one-line command succeeded:

```cmd
docker run -d --name ragforge-postgres -e POSTGRES_USER=ragforge -e POSTGRES_PASSWORD=ragforge_dev -e POSTGRES_DB=ragforge -p 5432:5432 -v ragforge_postgres_data:/var/lib/postgresql/data postgres:17
```

Validation:

```text
docker ps
CONTAINER ID   IMAGE         STATUS              PORTS                                         NAMES
c0ad67519c00   postgres:17   Up About a minute   0.0.0.0:5432->5432/tcp, [::]:5432->5432/tcp   ragforge-postgres

docker exec -it ragforge-postgres psql -U ragforge -d ragforge
psql (17.11 (Debian 17.11-1.pgdg13+2))

ragforge=# SELECT version();
PostgreSQL 17.11 (Debian 17.11-1.pgdg13+2) on x86_64-pc-linux-gnu,
compiled by gcc (Debian 14.2.0-19) 14.2.0, 64-bit
```

## 2026-09-08 - M0 engineering baseline

Implemented typed settings, deterministic identity helpers, version-one Pydantic
contracts, structured JSON logging, correlation/run IDs, Prometheus stage
metrics, PostgreSQL migration `0001`, ADR-001 through ADR-006, architecture and
contract documentation, Docker Compose health checks, and GitHub Actions CI.

Validation evidence:

```text
ruff format --check         source, test, and migration files formatted
ruff check                  passed
mypy                        15 source files passed
pytest tests/unit           4 passed
pytest tests/integration    1 passed
alembic current             0001 (head)
docker compose config       passed
MinIO                       healthy
Qdrant                      healthy
```

The migration integration test applied the head revision twice and verified
that PostgreSQL rejects duplicate `(document_id, content_sha256)` versions.

## 2026-09-08 - M1 ingestion implementation and local validation

Implemented filesystem and multipart-upload ingestion for Markdown, HTML, PDF,
and TXT, streaming SHA-256 snapshots, content-addressed MinIO objects, transactional
version/current-pointer updates, per-document concurrency locks, soft deletion,
durable run/attempt measurements, CLI commands, and document/health/metrics APIs.
Added migration `0002` for byte counts, duration, outcomes, and current-version
ownership. Alembic now reads application settings and honors explicit integration
test connections. CI starts MinIO and runs ingestion tests as well as schema tests.

Local verification:

- Ruff formatting/lint and strict mypy passed.
- 16 tests passed: 6 unit and 10 live PostgreSQL/MinIO integration tests.
- Tests use unique schemas/buckets and clean up only their own test resources.
- Verified repeated/changed/reverted content, concurrent duplicate requests,
  deletion/reactivation, upload and database commit failures, orphan-object retry,
  source changes during ingestion, size limits, version ownership, CLI, and API.
- Development database upgraded from `0001` to `0002 (head)` successfully.
- Third-party TestClient/httpx and AnyIO deprecation warnings remain; no new
  dependency was added solely to suppress them.

Remote CI has not been run for these uncommitted M1 changes. The API is local-only;
crash-abandoned run reconciliation remains M6 work. See `docs/ingestion.md` for
commands and retry/storage semantics.

## 2026-11-24 - M2 parsing, normalization, and data quality

Implemented versioned `text@1`, `markdown@1`, `html@1`, and `pdf@1` parsers behind
a registry that selects by MIME type, name, or `name@version`; a canonical
normalizer (NFC, line endings, invisible and control characters, whitespace,
titles, BCP 47 language tags, metadata); composable validation rules; durable,
idempotent quarantine records; deterministic Silver artifacts in a new Silver
bucket; lineage edges from versions to Silver records; bounded retries of
transient storage failures with one durable row per attempt; and Bronze digest
verification before parsing. Added migration `0003`, ADR-009,
`docs/normalization.md`, `ragforge reprocess` / `ragforge parsers`, and the
`/documents/{id}/reprocess`, `/normalizations`, `/quarantine`, and `/parsers` APIs.

Decisions:

- The normalization fingerprint covers the schema, normalizer, parser version,
  and every rule parameter. Library versions are excluded; golden files force a
  parser version bump when output changes.
- Silver artifacts contain no timestamps or run IDs, so reprocessing produces
  byte-identical objects and orphans from failed commits are safely adopted.
- Normalized text lives only in Silver objects (ADR-001); 0003 replaces the unused
  0001 `normalized_documents` table, guarded to refuse a non-empty table.
- charset-normalizer ranked cp1257/cp1250 above cp1252 for French and English
  Windows-1252 samples, so detection prefers cp1252 when it is a candidate and
  always records a warning. Front matter is never evaluated as YAML.
- Shared run/attempt and immutable-object helpers now back both stages. A
  mismatching existing object now raises `ArtifactIntegrityError` (HTTP 500)
  instead of `ValueError` (HTTP 422).

Local verification (Windows 11 10.0.26300, Docker Desktop, PostgreSQL 17, MinIO):

```text
ruff format --check / ruff check   passed
mypy (strict)                       29 source files passed
pytest tests/unit                   74 passed (15 golden files: 4 formats, valid and malformed)
pytest tests/integration            22 passed
alembic upgrade head                0002 -> 0003 (head); reapplied safely; downgrade tested
```

Integration tests cover traceability to Bronze, zero-read reruns, parallel
parser outputs, historical versions, quarantine once per configuration and
remediation by another parser, transient retry and exhausted retries with
exponential backoff, tampered Bronze objects, commit failure with Silver orphan
reuse, concurrent requests, request errors without runs, API, and CLI. The CLI
and a uvicorn server were also exercised against the development stack.

Known limitations: parsing runs in-process without sandboxing; single-byte
encoding detection can be wrong and is flagged; no OCR or statistical language
detection; normalization is invoked explicitly until M6 orchestration. The
encrypted PDF fixture uses RC4 so it parses without optional crypto packages.

## 2026-11-24 - CI object-storage image replacement

Remote CI failed at `docker compose up -d --wait minio` from commit `892a7c3` onward:
`pull access denied for minio/minio, repository does not exist`. The official
`minio/minio` Docker Hub repository and `quay.io/minio/minio:latest` no longer
resolve; local runs had worked only from an image cached in September 2025.
M2's lint, type, and unit steps had passed in CI; integration tests were skipped.

Compose now uses Chainguard's MinIO build (RELEASE.2026-11-23T00-10-37Z) pinned
by digest, so a removed or changed tag cannot silently alter the environment.
The image has bash but no curl, so the health check speaks HTTP over
`/dev/tcp`. It runs as root, like the former image: its default uid 65532
works on a fresh volume but cannot write volumes the former image created
(`unable to rename ... file access denied`), so root avoids a manual `chown`.

Verification: all 22 integration tests passed against the new image; the CI
step itself (`docker compose up -d --wait minio`, fresh volume, isolated
project) reached healthy in about eight seconds; and a copy of an existing
development volume opened with its buckets intact and object digests matching.
Existing local stacks switch images on their next `docker compose up`, reusing
the same `minio_data` volume.

When testing containers from Git Bash on Windows, set `MSYS_NO_PATHCONV=1`: it
otherwise rewrites arguments such as `server /data` into Windows paths.
