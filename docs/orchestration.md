# Orchestration and recovery (M6)

M6 runs every stage as a partitioned Dagster asset, makes failed work resumable,
and adds reconciliation, which finds and repairs divergence between PostgreSQL
and the derived stores. The domain services stay Dagster-free (ADR-005,
ADR-013). The same checkpointed pipeline runs from:

- Dagster: `ragforge.orchestration.definitions`
- the CLI: `build`, `backfill`, `status`, `reconcile`, `runs`, `failures`
- the API

## Layers

| Module | Role | Imports Dagster |
| --- | --- | --- |
| `orchestration.pipeline` | `DocumentPipeline`: runs one stage or all stages for a document from checkpoints | no |
| `orchestration.history` | `RunHistory`: runs with their attempts, and open failures | no |
| `orchestration.reconciliation` | `Reconciler`: checks and repairs | no |
| `orchestration.sequential` | `build_files` for `ragforge build` and benchmarks | no |
| `orchestration.definitions` | Dagster assets, jobs, sensor, schedules | yes (`orchestration` extra) |

## Checkpoints

Each stage has a `checkpoint(...)` method. It reads PostgreSQL metadata only,
never objects or vectors, and answers one question: has this stage already
finished for this input under the default configuration? The answer is one of:

| State | Meaning | Pipeline action |
| --- | --- | --- |
| `done` | The output exists (Silver record, chunk set, embedding set, lexical index set, or the `embedding_set → vector_collection` lineage edge) | report `unchanged`; record no run |
| `quarantined` | The input was rejected under this configuration | report `quarantined`; skip downstream |
| `pending` | Not done | call the stage service, which records a run |

The stage services already skip finished work inside a run (`_prior_outcome`).
A checkpoint goes further: a resumed or repeated pipeline records no new runs
for finished stages. The checkpoint input for each stage:

| Stage | Input |
| --- | --- |
| normalization | the current version |
| chunking | the default Silver artifact |
| lexical indexing | the chunk set |
| embedding | the chunk set |
| indexing | the embedding set |

Indexing counts as done once the lineage edge to its collection exists. That
edge is written in the same transaction as the run's success.

## Dagster definitions

Load with:

```powershell
uv sync --extra dev --extra documents --extra orchestration --locked
uv run dagster dev -m ragforge.orchestration.definitions
```

`pyproject.toml` also names the module under `[tool.dagster]`, so `dagster dev`
works without `-m` from the repository root. The `ragforge` resource builds
services from `RAGFORGE_*` settings, with one engine, one MinIO client, and one
Qdrant client shared by all of them.

**Assets.** The document assets are partitioned by the dynamic partition set
`documents` (document UUIDs). Each runs one stage:

| Asset | Stage | Depends on |
| --- | --- | --- |
| `bronze_document` | ingestion: re-reads a filesystem source when readable here; keeps the current Bronze version otherwise | — |
| `silver_document` | normalization | `bronze_document` |
| `gold_chunk_set` | chunking | `silver_document` |
| `lexical_index` | lexical indexing | `gold_chunk_set` |
| `embedding_set` | embedding | `gold_chunk_set` |
| `vector_index` | indexing | `embedding_set` |
| `retrieval_evaluation` (unpartitioned) | retrieval evaluation on `RAGFORGE_EVALUATION_DATASET` | `lexical_index`, `vector_index` |
| `lakehouse_export` (unpartitioned; with the `lakehouse` extra) | lakehouse sync, then pinning of new evaluations | `retrieval_evaluation` |

How an asset reports its result:

- **`created` or `unchanged`:** it materializes, with metadata for stage,
  status, input, output, run, and attempts.
- **Quarantined, or skipped** (deleted document, missing upstream): it logs an
  `AssetObservation` and yields nothing. Dagster then skips the downstream
  assets instead of failing them.
- **Correlation:** every stage run records the Dagster run's
  `ragforge/correlation_id` tag as its `correlation_id`, else the run ID. The
  sensor sets the tag to the correlation ID of the ingestion run that created
  the version, so the run continues the upload's trace (M7,
  [observability.md](observability.md)).

**Jobs.**

| Job | Runs |
| --- | --- |
| `document_pipeline` | every document asset for a partition |
| `document_processing` | every document asset except `bronze_document` |
| `date_backfill_job` | daily partitions (UTC, from 2024-01-01); every stage after ingestion for each document whose current version was ingested that day (`refresh_sources: true` re-reads sources first); adds missing document partitions and logs a materialization for each created output |
| `reconciliation_job` | config `repair`, `checks`, `abandoned_after_seconds` |
| `ingestion_job` | config `paths`: files or directories to ingest |
| `model_migration_build_job` | embeds the corpus with the candidate of the open [model migration](model-migration.md); config `limit`. Evaluating and promoting stay an operator's decision |
| `retrieval_evaluation_job` | the evaluation asset, then `lakehouse_export`, so the measured corpus is exported before it changes |
| `lakehouse_export_job` | `lakehouse_export` alone |
| `lakehouse_validation_job` | dbt models and data tests on the latest complete commit |
| `lakehouse_maintenance_job` | compaction, retention, and file cleanup; config `dry_run` |

The `lakehouse_*` definitions exist only when the `lakehouse` extra is installed
([lakehouse.md](lakehouse.md)).

**Sensor.** `document_sensor` reads the document change feed, `documents.updated_at`,
which ingestion and deletion both set. It:

- adds new partitions
- logs a Bronze materialization for each change
- requests one `document_processing` run per change, with run key
  `document:version:updated_at`
- ignores deleted documents

Because `updated_at` is a transaction start time, a slow transaction can commit a
time earlier than one already seen. The cursor therefore re-reads
`RAGFORGE_SENSOR_LOOKBACK_SECONDS` (300) behind its watermark and remembers the
change keys inside that window, so each change is handled once.

Event consumers (M8) are an alternative trigger for new documents. The two are safe
together, but one is enough: see [events.md](events.md).

**Schedules.** Every schedule and the sensor start stopped. Enable them in the
Dagster UI.

| Schedule | When (UTC) | Runs |
| --- | --- | --- |
| `daily_documents_schedule` | 01:00 | `date_backfill_job` for the previous day |
| `reconciliation_schedule` | 02:30 | reconciliation with `repair: true` |
| `evaluation_schedule` | Mondays 04:00 | `retrieval_evaluation_job` |
| `lakehouse_export_schedule` | hourly at :15 | `lakehouse_export_job` |
| `lakehouse_maintenance_schedule` | 03:30 | `lakehouse_maintenance_job` |
| `lakehouse_validation_schedule` | 05:00 | `lakehouse_validation_job` |

## Retries

There are two layers:

1. **Inside a stage.** Transient storage errors (connection failures, timeouts,
   retryable S3 codes, HTTP 408, 429, and 5xx from Qdrant, PostgreSQL
   `OperationalError`) are
   retried up to the stage's `*_MAX_ATTEMPTS`, with exponential backoff. Every
   attempt is a `stage_attempts` row.
2. **In Dagster.** If a stage still fails transiently, the error propagates.
   The step's `RetryPolicy` then runs it again:
   - `RAGFORGE_ORCHESTRATION_MAX_RETRIES` retries (2)
   - `RAGFORGE_ORCHESTRATION_RETRY_DELAY_SECONDS` delay (30), exponential with
     jitter

   Each Dagster retry records a new run.

Permanent errors (invalid input, integrity failures, conflicts, bugs) raise a
Dagster `Failure` with retries disabled. Its description is the same safe,
persisted message as `stage_attempts.error_message`. Quarantine is a decision,
not an error, and is never retried.

`date_backfill_job`, `reconciliation_job`, and `ingestion_job` use the same
`RetryPolicy` for their op. `date_backfill_job` finishes every document before
failing the partition. It allows a retry only when every failure was transient,
and a retry redoes only the failed documents, because the rest are
checkpointed. A reconciliation retry runs a new pass, which converges because
repairs are idempotent. An invalid `checks` value fails without retry.

## Resuming and backfilling

A failed stage leaves earlier stages' outputs in place. Running the same
partition, document, or day again:

- resumes at the failed stage, without reading objects or recording runs for
  finished stages
- redoes nothing when nothing failed

So backfills are safe to repeat and to run alongside Dagster.

```powershell
uv run ragforge status <document-uuid>
uv run ragforge backfill <document-uuid> [<document-uuid> ...]
uv run ragforge backfill --date 2026-12-18
uv run ragforge backfill --all --stage indexing
uv run ragforge backfill --all --refresh-sources
curl.exe -X POST http://127.0.0.1:8000/documents/<document-uuid>/pipeline
curl.exe http://127.0.0.1:8000/documents/<document-uuid>/pipeline
```

- **Output:** `backfill` prints one JSON line per stage that ran.
- **Failures:** a failing document doesn't stop the rest, and the command
  exits 1 at the end.
- **Dates:** `--date` selects documents by the creation time of their current
  version (UTC day).
- **Ingestion:** it runs only with `--refresh-sources` or `--stage ingestion`,
  because it re-reads sources and records a run even when nothing changed.

`ragforge build` ingests files and then runs the same pipeline. A quarantine
stops only the stages that depend on it: when lexical indexing is skipped,
embedding still runs.

## Run history and failures

Migration `0007` gives every run a subject:

- `stage`
- `input_type`: `source`, `version`, `normalization`, `chunk_set`,
  `embedding_set`, or `corpus`
- `input_id`
- `document_id`

Runs from before `0007` get their stage from their first attempt. They have no
subject, so they never appear among failures.

| Endpoint | CLI | Returns |
| --- | --- | --- |
| `GET /pipeline/runs/{id}` | — | one run with its attempts |
| `GET /pipeline/runs?document_id=&correlation_id=&stage=&status=&limit=` | `ragforge runs` | runs, newest first |
| `GET /pipeline/failures?stage=&include_resolved=&limit=` | `ragforge failures` | inputs whose latest run failed |

Each failure row carries:

- `run_count` and `attempt_count`: failed runs and failed attempts over the
  input's history
- `first_failed_at` and `last_failed_at`
- the latest `error_type` and `error_message`
- `latest_run_id` and `latest_status`

A later success resolves the failure. `include_resolved=true` still lists it,
with its history.

## Reconciliation

PostgreSQL is authoritative (ADR-001). Reconciliation compares it with MinIO,
the lexical index, and Qdrant, and finds derived rows that no current version
uses. By default it only reports; with `repair` it repairs and records the
result.

```powershell
uv run ragforge reconcile
uv run ragforge reconcile --repair
uv run ragforge reconcile --repair --check vectors --check objects
uv run ragforge reconcile --repair --check garbage --garbage-retention 0
curl.exe -X POST http://127.0.0.1:8000/reconciliation -H "Content-Type: application/json" -d '{\"repair\": true}'
curl.exe http://127.0.0.1:8000/reconciliation/reports
```

Each pass is a `reconciliation` stage run. It writes a `reconciliation_reports`
row holding every finding, and returns it. The CLI exits 1 when unrepaired
findings remain.

| Check | Finding | Repair |
| --- | --- | --- |
| `runs` | `abandoned_run`: `running` for longer than `RAGFORGE_ABANDONED_RUN_SECONDS` (6 h) | mark its running attempts and the run `failed` with `AbandonedRun`, so it appears among failures; a run that finished meanwhile keeps its outcome |
| `objects` | `missing_object` / `damaged_object` (size differs) for a Bronze version | re-read the filesystem source if its SHA-256 still matches; otherwise not repairable |
| `objects` | `missing_object` / `damaged_object` for a Silver artifact | regenerate from verified Bronze with the recorded parser; the SHA-256 must equal the recorded one |
| `objects` | `orphan_object`: no metadata references it | report only; ingestion reuses a matching object |
| `lexical` | `missing_lexical_texts`: an indexed chunk set's texts lack postings | drop the index set row and re-index |
| `vectors` | `missing_collection` | re-index each expected embedding set |
| `vectors` | `missing_points`, `mismatched_points` (payload `text_sha256` differs) | force re-index the embedding set |
| `vectors` | `unexpected_points`: claim a chunk set but are none of its chunks | delete them |
| `vectors` | `stale_points`: chunk set of a deleted document or superseded version | delete them and forget the lineage edge, so a version made current again is re-indexed |
| `vectors` | `unknown_points`: chunk set unknown to PostgreSQL | delete them |
| `vectors` | `unknown_collection`: prefixed collection without a registered model | report only |
| `garbage` | `inactive_embedding_set`, `inactive_lexical_index_set`: set of a deleted document or superseded version, unchanged for `RAGFORGE_GARBAGE_RETENTION_SECONDS` (7 days) | delete the set and its lineage edges, unless its version became current again |
| `garbage` | `unreferenced_vectors` (per model), `unreferenced_lexical_texts` (per analyzer): rows no retained set uses | delete them, page by page; postings go with their text |

The expected points are the embedding sets of active current versions that have
the `vector_collection` lineage edge. A current chunk set with points but no
edge yet is being indexed right now, so its points are left alone.

### Garbage collection

Vectors and lexical texts are shared by every set whose chunks contain the same
text (ADR-011, ADR-012), so they are deleted only once no set uses them. The
`garbage` check runs last and does two things (ADR-015):

1. It deletes the embedding sets and lexical index sets of deleted documents and
   superseded versions, once neither the document nor the set has changed for
   the retention period. A version restored within the window keeps its sets. A
   version restored after it is rebuilt by the pipeline, and only texts that no
   retained set shares are embedded and analyzed again.
2. It sweeps the vectors and lexical texts that no remaining set uses.

A report counts the rows that collecting the inactive sets and sweeping would
delete. The nightly `reconciliation_schedule` repairs, so collection happens
every night. Override the window per pass with `--garbage-retention`, or with
`garbage_retention_seconds` in the API body or the Dagster op config. With `0`,
every inactive set is collected at once.

Collection is safe while the pipeline runs. A set is deleted under a share lock
on its document row, so a version cannot become current again halfway through
the deletion. A sweep holds an advisory lock that every set-writing transaction
holds shared. A writer stores again any cached vector or text that a sweep
removed after it was read.

Repairs are idempotent, so a repeated or retried pass converges. Transient
errors during a repair fail the pass, and the stage retries it. Other repair
errors are recorded on the finding as `repair_error`.

## Failure and replay behaviour

| Situation | Behaviour |
| --- | --- |
| Transient error in a stage | Retried in the stage, then by Dagster; every attempt recorded |
| Permanent error | Run and attempt recorded `failed`; Dagster step fails without retry; listed by `/pipeline/failures` |
| Process killed mid-run | Run stays `running` until reconciliation marks it `AbandonedRun`; replaying the partition redoes the stage, because its checkpoint is still pending |
| Replay or backfill of finished work | Checkpoints report `unchanged`; no runs, no object reads |
| Document deleted | Ingestion asset skips it; downstream assets are skipped; reconciliation purges its points, and after the retention period its sets, vectors, and postings |
| New version ingested | Sensor requests a run; old version's points become `stale_points` until reconciliation; its sets are garbage after the retention period |
| Collected version made current again | The pipeline rebuilds its lexical index and embedding sets, reusing every vector and text still stored |
| Qdrant collection dropped | Reconciliation (or `ragforge index --force`) rebuilds it from PostgreSQL |
| Silver object lost | Reconciliation regenerates it byte-identically from Bronze |
| Bronze object lost, source gone | Reported as not repairable; Bronze is the system of record |

## Metrics

Besides the per-stage metrics, which also count `reconciliation` runs:

- `ragforge_reconciliation_findings_total{kind}`
- `ragforge_reconciliation_repairs_total{kind,result}`
- `ragforge_abandoned_runs_total{stage}`

## Limitations

- Reconciliation compares object sizes, not full SHA-256 digests. A same-size
  corruption is caught when a stage reads the object with verification.
- Vector checks compare point IDs and the payload text digest, not the vectors
  themselves.
- Reconciliation reads every point ID of each collection per pass, which is
  fine for thousands of chunks but not for millions.
- The pipeline and backfills use default configurations: the default chunking
  configuration and the serving or selected embedding model. Other
  configurations are still run explicitly per stage.
- The date backfill selects by current version creation time. A document
  re-ingested later moves to the later day.
- The Dagster deployment is local (`dagster dev`). A production instance needs
  its own `DAGSTER_HOME`, run storage, and daemon.
- Orphan objects and unknown collections are reported, never deleted.
- Garbage collection treats every chunk set of a current version as current, so
  sets under older normalization or chunking configurations of a current
  version, and sets under other models, are kept. Chunk sets, chunks, and Silver
  and Bronze objects are never collected.
