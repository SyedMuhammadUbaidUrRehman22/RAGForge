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

## 2026-12-04 - M3 versioned chunking

Implemented a dependency-free `words@1` tokenizer and three chunkers, `fixed@1`,
`sentence@1`, and `recursive@1` (the default). All three share one packing algorithm
and sit behind a versioned registry. Also added:

- a chunking configuration registry (`chunking_configurations`) and
  deterministic chunk set and chunk IDs derived from the Silver artifact
- seven composable chunk validation rules, plus a `chunk` rejection for chunker
  failures, with chunking-stage quarantine
- Gold chunk sets and chunks in PostgreSQL, with lineage edges from Silver
- a stage runner (`ragforge.processing.stage`) shared by normalization and chunking
- migration `0004`, ADR-010, and `docs/chunking.md`
- the `ragforge chunk`, `ragforge chunkers`, and `ragforge benchmark-chunking` commands
- the `/normalizations/{id}/chunk`, `/chunk-sets`, `/chunks`, `/chunkers`, and
  `/chunking/configurations` APIs, and the `ragforge_chunks_created_total` metric

Decisions:

- Chunks derive from `normalization_id`, not `version_id` as the M0 rule had it.
  One version can have several Silver artifacts with different text (ADR-010).
- Chunk text is stored in PostgreSQL next to its offsets, token count, and SHA-256.
  Embedding and lexical retrieval read chunks one at a time. The Silver artifact
  remains the authoritative full text.
- Each chunk is an exact slice of the Silver text with no surrounding whitespace.
  The database enforces `length(text) = end_offset - start_offset`.
- For `sentence@1` and `recursive@1`, overlap is a maximum made of whole sentences
  (or weaker units only when the previous chunk ended at one). Chunk starts and
  ends strictly increase.
- The default of 256 tokens with an overlap of 32 leaves headroom below 512-token
  embedding models, because `words@1` only approximates subword counts.
- `0004` replaces the unused `0001` `chunks` table and refuses a non-empty table.
  Quarantine uniqueness now includes `normalization_id` (`NULLS NOT DISTINCT`).
- `Rule` and `RuleSet` are now generic over the validated candidate. The
  normalization configuration, and therefore its fingerprints, is unchanged.
- Hypothesis (6.170.17) was added to the `dev` group for property tests.

Local verification (Windows 11 10.0.26300, Python 3.12.14, Docker Engine 29.7.2,
PostgreSQL 17.11, MinIO):

```text
ruff format --check / ruff check   passed (59 files)
mypy (strict)                       38 source files passed
pytest tests/unit                   114 passed (40 chunking: 31 unit, 6 golden, 3 property)
pytest tests/integration            34 passed (10 chunking, 4 migration)
alembic upgrade head                0003 -> 0004 (head) on the development database; reapplied safely
```

The property tests generate up to 800 random cases checking that chunks reconstruct
from offsets, cover all non-whitespace text, respect size and overlap bounds,
pass validation, and are reproducible. They also check that `fixed@1` windows are
exact. The golden files pin the chunks of 5 fixtures (prose, hard-wrapped text,
structured text, CJK, and long runs) for every chunker.

The integration tests cover:

- traceability to Silver, and reruns that do no reads or writes
- parallel chunk sets for configuration changes
- quarantine once per configuration, and remediation with another configuration
- transient retry, and exhausted retries
- a corrupted Silver artifact failing without a retry
- a failed commit leaving no chunks, with a retry that succeeds
- concurrent requests creating one chunk set
- request errors recording no runs
- the API and the CLI
- `0004` downgrade and reapply, and the database constraints on chunk ownership
  and exact slices

A manual run used the development stack. `ragforge ingest` and `reprocess` were
run on `IMPLEMENTATION_PLAN.md`. Then `ragforge chunk` produced 15 chunks
(`created`). The same command returned `unchanged` with the same `chunk_set_id`.
`--chunker sentence --chunk-size 512` created a parallel 7-chunk set. On a uvicorn
server, `POST /normalizations/{id}/chunk` with `fixed`, size 128 created a third set
of 26 chunks. `GET /normalizations/{id}/chunk-sets` listed all three sets,
`GET /chunk-sets/{id}/chunks` returned chunks in order, and an unknown chunk set
returned 404.

Benchmark (`RAGForge_Blueprint.md`, `IMPLEMENTATION_PLAN.md`, `tests/fixtures`:
15 documents, 6,627 tokens, defaults 256/32):

```text
chunker      chunks   mean  fill   dup end:para end:sent end:mid start:sent
fixed@1          40  185.7  0.73  0.12     0.0%     0.0%   56.0%       8.0%
recursive@1      43  169.7  0.66  0.10    92.9%    92.9%    0.0%      96.4%
sentence@1       41  175.7  0.69  0.09    65.4%    92.3%    0.0%      96.2%
```

All columns except throughput were identical across three invocations.
Throughput ranged from about 0.37 to 1.17 million tokens per second with no
consistent ordering between chunkers. Results at size 128 are in
`docs/chunking.md`.

Remote CI has not yet run these changes. The TestClient/httpx and AnyIO
deprecation warnings from M1 remain.

Known limitations:

- `words@1` token counts must be checked against the embedding model's
  tokenizer in M4.
- Sentence detection is rule-based and English-centric beyond CJK full stops.
- Chunk sets are built in memory.
- Semantic chunking is deferred until embeddings exist.
- Chunking is invoked explicitly until M6 orchestration.

## 2026-12-06 - M4 incremental embeddings and vector indexing

Implemented:

- an embedding model interface with a version-aware registry; `hashing@1`, a
  dependency-free deterministic feature-hashing model (the default); and pinned
  Sentence Transformers models declared in settings and loaded lazily (`ml` extra)
- an embedding model registry (`embedding_models`) and configuration registry
  (`embedding_configurations`), with `model_id` derived from the model fingerprint
- content-addressed vectors (`embedding_vectors`, keyed by model and chunk text
  SHA-256) stored as little-endian float32 with a SHA-256 and norm, and embedding
  sets that record which chunk set was embedded under which configuration
- input and vector validation rules (`input_tokens`, `dimension`, `finite`,
  `norm`) with embedding-stage quarantine scoped to the chunk set
- idempotent, self-healing Qdrant indexing: one collection per model, point ID =
  chunk ID, provenance payloads, writes only when points are missing
- lineage edges from chunk sets to embedding sets and from embedding sets to
  vector collections; Qdrant 408/429/5xx and connection errors are transient
- migration `0005`, ADR-011, `docs/embeddings.md`, the `ragforge embed`, `index`,
  and `embedders` commands, seven API endpoints, and two metrics

Decisions:

- Vectors are keyed by `(model_id, text_sha256)`, not by chunk. Chunk IDs change
  whenever a version, parser, or chunking configuration changes; text often does
  not. The 0001 `embedding_records` table is replaced, guarded to refuse a
  non-empty table.
- A chunk longer than the model's input limit, counted by the model's tokenizer,
  quarantines the chunk set rather than being truncated. This closes the M3
  limitation that `words@1` only approximates subword counts.
- Model errors fail the run instead of quarantining: they are defects, not data.
- Vectors live in PostgreSQL `bytea` (about 1.5 KiB each at 384 dimensions).
  Qdrant stores no text and is rebuilt from PostgreSQL.
- `hashing@1` uses only correctly rounded IEEE operations in a fixed order; a
  unit test pins the bytes of one vector, so an unversioned change fails.
- Sentence Transformers specs must name an immutable revision. No default
  model hash is shipped, because none could be verified from this environment.
- The Qdrant client (1.19) skips its version check against the pinned server
  (1.15.4), which would otherwise make a request when services start.

Local verification (Linux cloud container, Python 3.12, Docker Engine 29.9.3,
PostgreSQL 17, Qdrant 1.15.4):

```text
ruff format --check / ruff check   passed (69 files)
mypy (strict)                       45 source files passed
pytest tests/unit                   126 passed (12 embedding)
pytest tests/integration            49 passed (13 embedding/indexing, 2 migration)
alembic upgrade head                0004 -> 0005 (head) on the development database
```

The pinned MinIO image (`cgr.dev`) and the model hub were blocked by this
environment's network policy. Integration tests therefore ran against `moto`'s
S3-compatible server on port 9000 instead of MinIO; the full M1-M3 suite also
passed against it. CI still uses the pinned MinIO image.

The integration tests cover:

- traceability to chunks, float32 round-tripping, digests, the model registry,
  lineage, and reruns that read nothing
- reuse across a new document version, a second document with the same text, and
  a parallel model; the model is not called when every text is cached
- quarantine for over-long inputs and NaN vectors, once per configuration
- transient retry, model defects failing without partial output, and tampered
  vectors or chunks failing without retry
- a failed commit leaving no vectors, sets, or registry rows
- concurrent requests creating one embedding set
- request errors recording no runs, the API, and the CLI
- indexing: idempotence, payloads, nearest-neighbour lookup, restoring a deleted
  point, a mismatched collection, and an unavailable Qdrant retried with backoff
- `0005` downgrade and reapply, and the vector-length, dimension, and quarantine
  constraints

A manual run used the development database, Qdrant, and the S3 stand-in.
`RAGForge_Blueprint.md` was ingested, normalized, and chunked into 15 chunks.
`ragforge embed` created an embedding set of 15 new vectors; a rerun returned
`unchanged`. `ragforge index` wrote 15 points to `ragforge_hashing-1_232a6ab6bf7a`;
a rerun returned `unchanged`. After one sentence was edited and the file
ingested again, the new version's 15 chunks needed 1 new vector. On a uvicorn
server, `/health`, `/embedding/models`, a forced `POST /embedding-sets/{id}/index`,
and `/metrics` responded as expected.

Remote CI has not yet run these changes. The TestClient/httpx and AnyIO
deprecation warnings from M1 remain.

Known limitations:

- Loading real Sentence Transformers weights is unverified; the wrapper is
  tested with a fake model.
- Points of deleted documents stay in Qdrant until M6 reconciliation.
- Shared vectors are never garbage-collected.
- Semantic chunking is still deferred.
- Embedding and indexing are invoked explicitly until M6 orchestration.

## 2026-12-06 - M5 retrieval and retrieval evaluation

Implemented:

- the `terms@1` analyzer, and a content-addressed lexical index (`lexical_texts`,
  `lexical_postings`, `lexical_index_sets`) built by the idempotent
  `lexical_indexing` stage, with digest verification, advisory locks, and retry
- BM25 (Lucene IDF, `k1 = 1.2`, `b = 0.75`) over corpus-relative statistics;
  vector search through the model's Qdrant collection, filtered to the corpus;
  hybrid retrieval with reciprocal rank fusion (k = 60)
- a reranker registry: `proximity@1` (built in, deterministic) and pinned
  cross-encoders declared in settings (`ml` extra, loaded lazily)
- the corpus rule: one chunk set per active document's current version under a
  chunking configuration, so deleted documents and old versions are excluded
  even though their Qdrant points remain
- retrieval configuration fingerprints, and recorded runs and hits with a corpus
  digest; evaluation runs with dataset SHA-256 and per-question metrics
- Recall@K, Precision@K, MRR, and nDCG@K at chunk level, plus document Recall@K
  and MRR; a 32-question dataset over this repository's documentation
- `ragforge build` (every stage for files or directories, sequentially),
  `lexical-index`, `retrieve`, `rerankers`, and `evaluate-retrieval`
- five API endpoints and two metrics
- migration `0006`, ADR-012, and `docs/retrieval.md`

Verified locally on 2026-12-06:

- Ruff format and check passed, and strict mypy passed on 52 source files.
- 135 unit tests and 60 integration tests passed. The backing services were
  PostgreSQL 17 and Qdrant 1.15.4. As in M4, the object store was the moto
  S3-compatible server on port 9000, because the MinIO image could not be
  pulled here.
- The integration tests cover:
  - lexical indexing: idempotence, reuse of texts across versions, integrity
    failures, and request errors
  - BM25 scores against a hand-computed formula
  - each method ranking the expected document first
  - recorded runs read back identically, and deterministic repeats
  - the corpus following new versions, deletions, and document filters
  - partly indexed corpora reported, not searched
  - the evaluator end-to-end
  - the API, the CLI, and the `0006` downgrade, reapply, and refusal while runs
    exist

Benchmark run:

- Database: a separate one, `ragforge_bench`.
- Build: `ragforge build README.md RAGForge_Blueprint.md docs` ran every stage
  on 17 files.
- Evaluation: `ragforge evaluate-retrieval examples/retrieval/ragforge-docs.jsonl`
  gave, at K = 10:

  | Configuration | R@10 | MRR | nDCG@10 |
  | --- | ---: | ---: | ---: |
  | bm25 | 0.875 | 0.577 | 0.647 |
  | vector | 0.547 | 0.305 | 0.337 |
  | hybrid | 0.812 | 0.515 | 0.568 |
  | hybrid+proximity | 0.844 | 0.597 | 0.636 |

- A rerun gave identical numbers.

The vector side uses `hashing@1`, which is lexical, so the comparison is between
lexical signals. Hybrid fusion is not shown to help here, and a semantic-model
comparison remains to be run where weights can be downloaded.

Remote CI has not yet run these changes.

Known limitations:

- BM25 scoring runs in Python over postings fetched from PostgreSQL.
- The Qdrant corpus filter lists every chunk set ID in the corpus.
- No stemming or stop words.
- Cross-encoders and real embedding models are unverified against real weights.
- Postings, like vectors, are never garbage-collected.
- `ragforge build` is sequential until M6 orchestration.

## 2026-12-19 - M6 Dagster orchestration and recovery

Implemented:

- metadata-only `checkpoint(...)` methods on every stage service, and
  `DocumentPipeline`, which runs a document's stages in dependency order from
  checkpoints, so a resume or backfill records no runs for finished stages and
  reads no objects; a quarantine blocks only the stages that depend on it
- migration `0007`: a subject on every run (`stage`, `input_type`, `input_id`,
  `document_id`, with stage backfilled from attempts) and `reconciliation_reports`
- `RunHistory`: runs with attempts, and open failures with run and attempt
  counts, first and last failure times, and the latest error
- `Reconciler`: `runs`, `objects`, `lexical`, and `vectors` checks with
  idempotent repairs, recorded as `reconciliation` runs with a stored report
- Dagster definitions (`orchestration` extra, Dagster 1.13.21):
  - six document assets on a dynamic `documents` partition set, plus a
    `retrieval_evaluation` asset
  - a sensor on the `documents.updated_at` change feed
  - a daily-partitioned backfill job, and reconciliation and ingestion jobs
  - daily, nightly-repair, and weekly-evaluation schedules, all stopped by default
  - `RetryPolicy` from settings on every asset and op
- `ragforge build` rebuilt on the pipeline; new `status`, `backfill`,
  `reconcile`, `runs`, and `failures` commands
- eight API endpoints, among them `GET /pipeline/runs/{id}` and
  `GET /pipeline/failures`, and two metrics
- ADR-013 and `docs/orchestration.md`

Deferred items closed:

| Deferred from | Item | Now |
| --- | --- | --- |
| M1 | crash-abandoned `running` runs | the `runs` check marks them `AbandonedRun` |
| M2 | normalization triggered after ingestion | the sensor requests a run for every new version |
| M4 | Qdrant points of deleted documents and old versions | `stale_points` repair deletes them |
| M5 | sequential `ragforge build` | runs the checkpointed pipeline |

Decisions:

- Domain code stays Dagster-free (ADR-005). Dagster is one adapter over
  `DocumentPipeline`, alongside the CLI and API, so checkpoints and failure
  history do not depend on the Dagster instance's storage.
- Failures are derived from `pipeline_runs` (latest run per stage and input),
  not kept in a separate table that could drift from the runs.
- Transient errors are retried inside the stage, then by Dagster. Permanent
  errors raise a `Failure` with retries disabled.
- Reconciliation only reports unless asked to repair. Orphan objects and
  unknown collections are never deleted.
- The sensor cursor keeps a lookback overlap plus the change keys it has seen,
  so a change committed late inside the overlap is not missed or handled twice.
- Purging stale points also forgets their lineage edge, so a version made
  current again is re-indexed rather than reported as done.

Verified locally on 2026-12-19:

- Ruff format and check passed, and strict mypy passed on 56 source files.
- `dagster definitions validate` passed for `ragforge.orchestration.definitions`.
- 144 unit tests and 68 integration tests passed. The last full integration run
  took 96 s, and a PostgreSQL monitor sampling every 3 s saw no query waiting
  longer than 3 s. Two earlier full runs were slower: one had one setup error in
  `test_retrieval.py`, whose detail was not captured, and one stalled 132 s in a
  fixture setup. Neither recurred in the full run or in three more runs of the
  retrieval and orchestration files, so the cause is unconfirmed.
- The backing services were PostgreSQL 17.11 and Qdrant 1.15.4. Unlike M4 and
  M5, the object store was MinIO itself: `cgr.dev/chainguard/minio`
  RELEASE.2026-11-23T00-10-37Z, pinned by digest.
- The M6 integration tests cover:
  - a stage failing twice, then resuming without calling earlier stages or
    reading objects, and the failure resolved but still listed with history
  - Dagster assets: retries in-process, run IDs as correlation IDs, a resume
    that creates only the failed stage's run, and a deleted document skipped
  - document and date backfills through the API, CLI, and Dagster, repeated
    without new runs; the sensor requesting each change once
  - deliberately introduced drift: deleted, altered, unexpected, unknown, and
    stale points; missing Silver and Bronze objects; missing postings; and an
    abandoned run. Every finding was detected and repaired except the Bronze
    object with no source, the next pass was clean, and retrieval still worked.
  - a dropped collection rebuilt, and an old version's points purged
  - migration `0007` backfill, downgrade, reapply, and refusal while subjects exist
- An end-to-end smoke on a separate database (`ragforge_m6_smoke`, since
  dropped) ran `ragforge build README.md docs`:
  - The first build created all six stages for 20 files. A repeat created
    nothing.
  - `backfill --all` returned 100 `unchanged` stage reports and recorded no runs.
  - With the Qdrant collection dropped and one Silver object deleted,
    `reconcile` reported 21 findings (20 `missing_collection`, one per embedding
    set, and 1 `missing_object`) and exited 1.
  - `reconcile --repair` repaired all 21, the next pass found none, and vector
    retrieval worked against the rebuilt collection.
- One existing unit test compared a dataset path with a raw path where the code
  uses the canonical one. On Windows, case normalization made them differ. The
  test now uses `canonical_file`, which is what the code uses.

Remote CI has not yet run these changes.

Known limitations:

- Reconciliation compares object sizes, not digests, and vector payload digests,
  not vectors. It reads every point ID per pass, which suits thousands of
  chunks, not millions.
- The pipeline and backfills use default configurations. Other chunking
  configurations and models are still run per stage.
- The date backfill selects by current version creation time.
- The Dagster deployment is local (`dagster dev`). A production instance needs
  its own `DAGSTER_HOME`, run storage, and daemon.
- Orphan objects and unknown collections are reported, never deleted.
- Lexical postings are still never garbage-collected.

## 2026-12-20 - M7 operational observability

Implemented:

- OpenTelemetry tracing. The API and SDK are now core dependencies. OTLP/HTTP
  export and SQL statement spans come with the `observability` extra.
  - `CorrelationIdGenerator` makes a root span opened inside
    `correlation_scope(id)` use the correlation UUID as its trace ID.
  - A pure ASGI `CorrelationMiddleware` validates `X-Correlation-ID` (422 for a
    non-UUID), echoes it on every response, extracts W3C `traceparent`, and
    names server spans and HTTP metrics by route template.
  - Each CLI command is one `cli.<command>` trace. `--correlation-id` is on
    `ingest`, `reprocess`, `build`, `backfill`, `reconcile`, and `retrieve`.
  - Each Dagster step runs in `step_scope`, a correlation scope plus a
    `dagster.step` span. The sensor tags each run with the correlation ID of
    the ingestion run that created the version.
  - Spans cover stages and their attempts, pipeline runs, object-store,
    vector-index, and model calls, retrieval phases, reconciliation checks, and
    SQL statements.
  - Failed spans hold the exception type and only a message already safe to
    persist.
  - Log lines carry `trace_id` and `span_id`.
- Metrics:
  - in-process HTTP, SQL statement, object-store (with bytes), vector-index,
    model-call, and build-info metrics
  - `StateCollector`, which derives pipeline state from PostgreSQL at scrape
    time: finished runs and attempts, retries, quarantine volume, open failures,
    running and stalled runs, backlog per stage, documents, stored records, and
    storage bytes per layer. It reports `ragforge_state_scrape_success 0` when
    PostgreSQL is unavailable.
- `make_engine(settings)`, the single engine factory. It pings pooled
  connections, sets a connect timeout (`RAGFORGE_DATABASE_CONNECT_TIMEOUT_SECONDS`,
  default 5 s), and instruments the engine.
- Provisioning as code under `infrastructure/`:
  - Prometheus scrape config, 12 recording rules, and 12 alert rules, with
    promtool unit tests that give every alert a forced error and a healthy case
  - an Alertmanager route
  - Grafana datasources and two dashboards: `RAGForge / Service` and
    `RAGForge / Pipeline`
  - Compose services for Prometheus 3.17.0, Alertmanager 0.35.1, Grafana
    13.3.3, and Jaeger 2.23.0 under the `observability` profile, pinned by
    digest and bound to 127.0.0.1
- Runbooks for service unavailability, high failure rate, stalled work, and
  quarantine spikes. Every alert links to one.
- CI runs promtool `check config` and `test rules`, and validates the
  observability Compose profile.
- ADR-014 and `docs/observability.md`.

Decisions:

- A correlation ID is the trace ID. The ID already crosses process boundaries
  through `pipeline_runs` and Dagster run tags, so the trace does too, with no
  context propagation through the sensor.
- Pipeline alerts use state read from PostgreSQL, not counters inside the
  process that did the work. Dagster step processes and CLI commands exit, and
  their counters with them. Runs, attempts, and quarantine records are never
  deleted, so their counts behave as counters.
- A missing object answered by the store counts as a successful operation. Only
  failures of the store itself count as object-store errors.
- `/metrics` and `/health` are counted but not traced. The API traffic recording
  rules exclude them. Otherwise scrapes, four a minute, would satisfy the error
  alert's 20-request volume guard on an idle API.
- SQL spans attach OpenTelemetry's `EngineTracer` to each engine directly.
  `SQLAlchemyInstrumentor` is a process-wide singleton that would skip a second
  engine.

Verified locally on 2026-12-20:

- Ruff format and check passed, and strict mypy passed on 61 source files.
- `dagster definitions validate` passed.
- 207 unit tests and 78 integration tests passed.
- promtool `check config` and `test rules` passed: 12 alerts, each with a firing
  and a quiet case. amtool `check-config` passed, and so did
  `docker compose --profile observability config`.
- The backing services were PostgreSQL 17.11, MinIO
  `cgr.dev/chainguard/minio` (pinned by digest), and Qdrant 1.15.4.
- New integration tests cover:
  - an API upload processed by Dagster under the upload's correlation ID
  - one correlation ID as the trace of every stage, store, and model call of a
    pipeline run, and a resumed run recording its skipped stages as events
  - an object-store failure failing the stage span and both the stage and
    object metrics
  - state metrics following a document from ingestion to failure
  - a database outage reported as `ragforge_state_scrape_success 0`
  - a normalization failure forced through the API, then read back from
    `/metrics` under the series and labels the alerts use
- An end-to-end check ran on a separate database (`ragforge_m7_e2e`) and
  separate buckets (both since removed), with the observability profile up and the API exporting to
  Jaeger over OTLP:
  - Prometheus scraped the API.
  - A document was uploaded, its Bronze object removed, and reprocess called 25
    times, then once every 10 s for 7 minutes. Every call returned 500 and
    echoed its correlation ID.
  - Jaeger returned the trace under the correlation ID's hex, with spans from
    the HTTP request through `stage.normalization`, `stage.attempt`,
    `object.get`, and SQL statements.
  - `RagforgeApiHighErrorRatio` (5-minute `for:`) and, for normalization,
    `RagforgePipelineStageFailureRatio` (10-minute `for:`) fired and reached
    Alertmanager with their runbook URLs. `RagforgePipelineBacklogNotDraining`,
    whose `for:` is 30 minutes, was still pending when the check ended.
  - Grafana provisioned both dashboards and fetched the trace through its
    Jaeger datasource. Every dashboard query ran against the live Prometheus
    without error.
- Running the runbook SQL found one query that the local `public` schema
  (still at migration 0004) could not answer. The same query is valid at
  migration 0007. The other runbook commands were checked against the CLI's
  options.

Remote CI has not yet run these changes.

Known limitations:

- Grafana opens traces by ID. Its Jaeger health check and service search fail
  against Jaeger 2.23, which no longer serves the legacy `/api/services`.
  Search runs in Jaeger's own UI.
- Jaeger uses in-memory storage, and Alertmanager's receiver has no notifier.
- The state metrics assume one API replica. Dagster and CLI processes are not
  scraped, so their in-process latencies are not collected.
- The first occurrence of a new route and status pair is not counted by
  `rate()`. A sustained failure is.
- The PostgreSQL indexes `pipeline_runs (status, stage)` and
  `stage_attempts (stage, status)` would speed the state queries on large
  histories. No migration adds them yet.

## 2026-12-20 - Garbage collection of vectors and postings

Problem: vectors (`embedding_vectors`) and lexical postings were never deleted.
Every superseded version and deleted document kept its embedding set, lexical
index set, vectors, and postings, so storage grew without bound.

Implemented (ADR-015):

- `ragforge.storage.garbage.GarbageCollector`. It deletes the embedding and
  lexical index sets of deleted documents and superseded versions, once
  unchanged for `RAGFORGE_GARBAGE_RETENTION_SECONDS` (default 7 days), with their
  lineage edges. It then sweeps, one page of 1,000 keys per transaction, the
  vectors and lexical texts that no remaining set uses. Postings go with their
  text.
- A `garbage` reconciliation check, last in `CHECKS`, with the findings
  `inactive_embedding_set`, `inactive_lexical_index_set`,
  `unreferenced_vectors`, and `unreferenced_lexical_texts`. A report counts what
  a repair would delete. The nightly `reconciliation_schedule` repairs, so it is
  the periodic collection. The window can be overridden with
  `--garbage-retention`, or with `garbage_retention_seconds` in the API body or
  the Dagster op config.
- Concurrency:
  - A set is deleted under `FOR SHARE` on its document row, after rechecking
    that it is still collectable.
  - Sweeps take an advisory lock exclusively. Embedding and lexical indexing
    take it shared in their write transaction, and store again any cached
    vector or text a sweep removed after they read it. Before this change, such
    a race failed the embedding with `ArtifactIntegrityError`, and silently gave
    a lexical index set missing postings.
- Migration 0008: `ix_lexical_postings_text` on
  `lexical_postings (analyzer, text_sha256)`, for the cascade from
  `lexical_texts`.

Verified locally on 2026-12-20:

- Ruff format and check passed, and strict mypy passed on 62 source files.
- 210 unit tests (3 new) and 83 integration tests (5 new) passed. The new
  integration tests cover:
  - a superseded version and a deleted document are reported, then collected
  - text shared with a live copy survives the sweep
  - stale points are purged and every check is clean afterwards
  - restoring the version re-embeds only the swept texts
  - a version made current again is not collected
  - the API and CLI options work
  - writers restore rows swept between their read and their write
  - the lock modes exclude each other
  - migration 0008 downgrades and reapplies
- With the restore in either writer disabled, the race test fails.
- On 400k synthetic postings in a scratch schema (since dropped), sweeping
  4,000 texts took 0.4 s with the new index and 90.5 s without it. The sweep
  page uses the primary-key index.

Remote CI has not yet run these changes.

Known limitations:

- Sets under older normalization or chunking configurations of a current
  version, and under other models, are kept. They are current by the definition
  reconciliation uses.
- Chunk sets, chunks, and Bronze and Silver objects are never collected.

## 2026-12-22 - M8 event-driven processing

Implemented (ADR-016, `docs/events.md`):

- Versioned event contracts in `ragforge.domain.events`: an envelope with event,
  causation, correlation, and aggregate IDs, a type, a time, and a payload schema
  version; nine event types on six topics. Golden files freeze version 1.
- A transactional outbox. Ingestion, deletion, and every stage write their event in the
  transaction that commits their result. `OutboxRelay` publishes in order, and one relay
  is active at a time.
- One idempotent consumer per stage. It runs the stage through the existing
  `DocumentPipeline.run_stage` for the document's current version, and records the
  outcome in `event_deliveries` before the offset is committed.
- Delayed retries on a topic per consumer, dead letters in PostgreSQL with the original
  message and the full failure context, and selective replay or discard. An event that
  keeps cutting its consumer short is dead-lettered as `ConsumerInterrupted`.
- `ragforge events topics|relay|work|status|dead-letters|replay|discard`, and the
  `/events/status` and `/events/dead-letters` APIs.
- Migration 0009: `event_outbox`, `event_deliveries`, `dead_letters`. Its downgrade
  refuses to drop unpublished events or open dead letters.
- Four state metrics, two alerts (`RagforgeOutboxNotDraining`,
  `RagforgeDeadLettersOpen`), a dashboard row, and the event delivery runbook.
- Redpanda v26.2.8 under the `streaming` Compose profile, pinned by digest and bound to
  127.0.0.1. CI starts it and runs the broker tests.

Decisions:

- Events are signals. A consumer never applies an event's contents, so order and
  staleness cannot corrupt the current state, and no version comparison is needed.
- A stage that ran announces its own output. A consumer that finds its stage already done
  announces it only when a later stage is still pending. Without the first half, a
  document returning to an old, partly processed version would stall. Without the second,
  every event for finished work would echo through the whole chain.
- An indexing run that finds every point present but had not recorded completion does
  announce. Otherwise, after a kill between writing the points and committing,
  `document.indexed` would never be published.
- Dead letters are rows, not a topic, because they need selection, status, and a lifetime
  longer than the broker's retention.
- `RAGFORGE_EVENTS_ENABLED` defaults to false. Without a relay the outbox only grows.
- The blueprint's `embeddings.requested` topic is omitted. `document.chunked` already
  makes embedding due.

Verified locally on 2026-12-22:

- Ruff format and check passed, and strict mypy passed on 68 source files.
- 243 unit tests (33 new) and 112 integration tests (29 new) passed, against
  PostgreSQL 17, MinIO, Qdrant 1.15.4, and Redpanda v26.2.8.
- promtool `check rules` and `test rules` passed: 14 alerts, each with a firing and a
  quiet case. Compose validated with the `observability` and `streaming` profiles.
- Exit criteria:
  - *Duplicate and out-of-order events do not corrupt current state.* The events of
    three versions of one document, a second document, and a deleted one were each
    delivered three times, in four shuffled orders. The current versions ended complete,
    the deleted document stayed unprocessed, no stage succeeded twice for one input, and
    there were no dead letters.
  - *A killed consumer recovers without lost or duplicated durable outputs.* Real consumer
    processes on a real broker were killed at two points: before the embedding result
    committed, and after it committed but before the event's outcome was recorded. A
    replacement finished every document, with one successful run per stage. A
    redelivery after the outcome is recorded is covered by the duplicate tests, not by a
    kill.
  - *Dead letters retain full failure context and can be selectively replayed.* Covered
    through the service, the API, and the CLI.
- Each of these changes, made in a scratch copy, broke the tests meant to catch it: no
  continuation event, no deduplication, no announcement after a cut-short indexing run,
  and committing offsets before handling.
- An end-to-end check ran the real API, a relay, and two worker processes on a separate
  database. 25 uploads completed. With the broker stopped, 10 more uploads were accepted
  and waited in the outbox. About 7 s after it restarted, all 10 were complete.
  `reconcile` then found nothing, and there were no dead letters.

One full run had a failure unrelated to M8. With five test groups running at once, Qdrant
took 14 s to answer a request, and the stage retried as designed.
`test_a_failed_stage_resumes_without_repeating_finished_work` expects no such retry. It
passed alone and in the final run.

Remote CI has not yet run these changes.

Known limitations:

- Consumers use the default chunking configuration and the selected embedding model, as
  backfills do.
- A document ingested while events were off has no event and needs `ragforge backfill`.
- An unreadable message is kept, but can only be discarded.
- A run cut short by a kill stays `running` until reconciliation marks it abandoned.
- The relay and the workers expose no `/metrics`, so broker-side consumer lag is not
  measured. aiokafka logs plain text, not JSON.
- The Compose broker is one node without authentication. TLS and SASL are not
  configurable yet.

## 2026-12-22 - M9 lakehouse and analytical scale

Implemented (ADR-017, `docs/lakehouse.md`):

- Seven Iceberg tables on MinIO: `documents`, `corpus_sets`, `normalized_documents`,
  `chunks`, `embeddings` (metadata, no vectors), `pipeline_facts`, and
  `evaluation_results`. The catalog is PyIceberg's SQL catalog in PostgreSQL.
- A commit protocol over several tables. One `lakehouse_commits` row names the snapshot of
  every table, in the transaction that also records which records were exported. The next
  writer sets back a snapshot that no commit names.
- `ragforge lakehouse sync`: incremental, batched, and resumable export, from a read-only
  PostgreSQL snapshot.
- Evaluation pins: after a sync, the corpus digest of each new evaluation is recomputed from
  the lakehouse, and the commit that gives the recorded digest is tagged and kept.
  `corpus` reproduces and verifies it later, and `query` runs SQL as of a commit, a time, or an
  evaluation, in DuckDB without external access.
- `evolve` and `backfill`: additive schema versions, applied as metadata only, then filled
  partition by partition. `normalized_documents` has a real second version (`word_count`).
- `maintain`: compaction, snapshot retention, and deletion of unreferenced files.
- `validate`: a dbt project in the package, with 5 models, 149 data tests, and 3 unit tests,
  run in-process on a DuckDB file.
- Dagster: a `lakehouse_export` asset that runs right after the evaluation in its job,
  validation and maintenance jobs, and three schedules. All need the `lakehouse` extra.
- Seven state metrics, three alerts (`RagforgeLakehouseSyncStale`,
  `RagforgeLakehouseRunFailed`, `RagforgeLakehouseCorpusNotReproducible`), a dashboard row, and
  the lakehouse runbook.
- Migration 0010: the catalog tables, `lakehouse_commits`, `lakehouse_commit_tables`,
  `lakehouse_exports`, `lakehouse_evaluation_pins`. Its downgrade refuses to drop commits.

Decisions:

- PostgreSQL stays the control plane. Data flows one way, and no pipeline module may import the
  lakehouse. Tests enforce it.
- A ledger of exported records instead of a timestamp watermark, because `created_at` is set
  when a transaction starts, so a slow one would be missed.
- Runs of `lakehouse_*` stages are not exported. Otherwise every sync would create work for
  the next one.
- Every Iceberg table gets a storage location of its own. Maintenance deletes unknown files
  under a table's location, and a shared one could hold the files of another database.
- PyIceberg 0.12 deletes no files when it expires snapshots, and has no compaction, so both are
  implemented here. Before it deletes anything, maintenance checks that every referenced file
  of every table exists.
- Trino is not introduced. ADR-017 lists the conditions that would justify it.

Verified locally on 2026-12-22:

- Ruff format and check passed, and strict mypy passed on 84 source files.
- 325 unit tests (82 new) and 156 integration tests (44 new) passed, against PostgreSQL 17,
  MinIO, Qdrant 1.15.4, and Redpanda v26.2.8. They ran in six parts, at most two at once. One
  unit test failed in the first run, because it took a write to the DuckDB file for one to
  PostgreSQL. It passed after its pattern was corrected.
- promtool `check config`, `check rules`, and `test rules` passed: 17 alerts, 12 recording rules.
- The wheel contains the dbt project.
- Exit criteria:
  - *Responsibilities are documented and enforced.* `docs/lakehouse.md` and ADR-017 describe
    them. Tests read the source for forbidden imports and writes, compare every other
    PostgreSQL table before and after a sync, and load the API without the extra.
  - *Time travel reproduces a prior evaluation corpus.* After documents were changed, deleted,
    and garbage-collected in PostgreSQL, `corpus` returned the recorded digest and the original
    texts, for BM25 and for vector evaluations whose embedding sets no longer exist.
  - *Schema evolution and a backfill complete without a reset.* Tables filled at version 1 in
    three monthly partitions were evolved and backfilled in two runs. Table UUIDs, earlier
    commits, and all other values were unchanged. A stopped backfill resumed.
- A sync process was killed twice, before the first commit ever and in a later batch. The
  next sync exported every record exactly once.
- Deliberate faults in each module were caught by its tests, for example ignored pins,
  expiry without the lock check, a report reset per attempt, and external access left on.
- An end-to-end check ran the README commands as separate processes on a scratch database: 34
  documents and 4 evaluations. After one document was rewritten, one deleted, and garbage
  collected, the old corpus came back with its digest (34 documents, 207 chunks), and all 152
  checks passed.

Remote CI has not yet run these changes.

Known limitations:

- Records that PostgreSQL deletes before any sync are not in the lakehouse.
- A corpus that existed only between two syncs is marked `diverged` and cannot be reproduced.
- The digest in PostgreSQL proves which chunk sets were evaluated. Their contents are checked
  by digests that are stored in Iceberg.
- A sync batch, a partition in a backfill or compaction, and a query result must fit in memory.
- Not tested: partitions large enough for several files after compaction, deletion of more than
  1000 files at once, and reading the tables with an engine other than PyIceberg.
- `reconcile` compares only the size of Silver objects. A damaged object of the same size makes
  every sync fail until it is deleted and repaired (runbook).
- The new dashboard row was checked for structure, not opened in Grafana. Its two panels on
  Iceberg operations stay empty while only the API is scraped.

## 2026-12-22 - M10 model migration, lineage, and showcase

Implemented (ADR-018, `docs/model-migration.md`, `docs/lineage.md`, `docs/showcase.md`):

- `ragforge models` and `/models/embeddings`: start, build, evaluate, promote, roll back, and
  cancel a migration of the embedding model. The candidate gets vectors and a collection of its
  own. Both models are measured on one dataset, corpus digest, and set of configurations.
- `serving_models`, an append-only log that says which model serves. Every process reads it per
  request, so a switch needs no restart.
- `subword-hashing@1`, a second deterministic model, so that there is a real candidate without
  downloads.
- `ragforge lineage` and two endpoints: from a recorded hit, or a chunk, back to the original
  bytes, with the version of every transformation. `--verify` proves each step from stored data.
- `ragforge demo`: a deterministic corpus with labelled questions and revisions, a closed-loop load
  generator for the API, and a showcase in a sandbox of its own that kills a worker, uses up
  retries, replays dead letters, and reconciles deliberate damage.
- Dagster `model_migration_build_job`, three state metrics, a dashboard row, and runbooks for model
  rollback and for restore, reindex, replay, and backfill.
- Migration 0011: five tables for migrations, reports, transitions, and the serving model.
- CI runs the showcase as `tests/e2e`.

Decisions:

- PostgreSQL decides which model serves, not a setting per process and not a Qdrant alias. A
  process also embeds documents and queries, so all of them must agree.
- A foreign key on a generated column refuses a promotion without a passing report of the same
  migration, whatever code writes the row.
- A promotion needs a complete index. A rollback needs only PostgreSQL and completes the index
  afterwards, because it is used when something is wrong.
- A process that lacks the serving model fails visibly instead of using its own default. The error is
  not a `ConflictError`, because the pipeline reads that as "skip this document".
- The new model is not called `hashing@2`. A selector without a version means the latest one, so
  every deployment configured with `hashing` would have switched without an evaluation.
- The backlog metric follows the serving model, so documents that a promotion left behind raise the
  existing alert. No new alert was needed.

Verified locally on 2026-12-22:

- Ruff format and check passed, and strict mypy passed on 94 source files.
- 359 unit tests (34 new), 184 integration tests (28 new), and 2 end-to-end tests passed, against
  PostgreSQL 17, MinIO, Qdrant 1.15.4, and Redpanda v26.2.8. The integration tests ran in two
  halves on separate scratch databases. One older test failed in that run, because it expected a
  single registered model; it was corrected and passed alone.
- promtool `check config`, `check rules`, and `test rules` passed, and the compose file is valid.
- Exit criteria:
  - *Migration never overwrites the incumbent index.* A test compares every point and stored vector
    of the incumbent before and after a migration, and the showcase compares a digest of its whole
    collection.
  - *Promotion requires a stored report; rollback is demonstrated.* Tests force the update in SQL
    without a report, with a failed one, and with one of another migration; PostgreSQL refuses each.
    A running API answered with the new model right after a promotion, and with the old one right
    after the rollback.
  - *Any hit can be traced.* Hits in PDF, HTML, Markdown, and legacy text documents were proven at
    every step. Tampering with the original, the artifact, the chunk, the vector, the point, or the
    edges was each reported at the right step.
  - *The final demo reports counts, skipped work, throughput, quality, and recovery.* A run with 500
    documents passed all 18 checks. Its numbers are in `docs/showcase.md`.
- On this repository's 41 documents and 32 questions, hybrid recall@10 rose from 0.594 to 0.844 and
  nDCG@10 from 0.364 to 0.638.
- The README commands ran on a scratch database, and so did the restore runbook: a dump was restored
  into an empty database after later changes and the loss of a collection. That showed that a last
  reconciliation is needed after the backfill, which the runbook now says.
- Eight deliberate faults, for example an ignored corpus change or an unproven parsing step, were each
  caught by a test.

Remote CI has not yet run these changes.

Known limitations:

- The showcase was run with 50 and 500 documents, not with the blueprint's 100,000.
- Hybrid queries took 0.6 s at the median with 500 generated documents and four clients. BM25 is
  computed in Python, and these documents share most of their words.
- Vectors and collections of models that no longer serve are kept. Nothing retires a model.
- A changed default model before the first promotion still switches without an evaluation.
- 32 and 64 questions detect large changes only. The new model's weights were chosen with the 32
  questions in view, so that comparison favours it.
- Real embedding weights were not tested. The simulated outage is a model that raises connection
  errors.
- Of the blueprint's sources, only files and uploads are implemented.
- The new dashboard row was checked for structure, not opened in Grafana.
