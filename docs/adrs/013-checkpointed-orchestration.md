# ADR-013: Dagster as an adapter over checkpointed stages, with reconciliation

Status: Accepted

## Context

M6 adds orchestration: partitioned assets, retries, schedules, sensors,
backfills, and recovery. Through M5, stages were invoked one at a time, or in
sequence by `ragforge build`.

- Every stage is already idempotent. It records runs and attempts in PostgreSQL
  and returns `unchanged` for work it has done. But it reaches that answer
  inside a new run, so a replay still records a run per stage.
- ADR-005 keeps domain code independent of any orchestrator. The CLI and API
  must keep working without Dagster installed.
- PostgreSQL is authoritative and the other stores are derived (ADR-001). Until
  M6, nothing removed Qdrant points of deleted documents or old versions, and
  nothing detected lost objects or crash-abandoned runs.

## Decision

- Each stage service gains a `checkpoint(...)` method. It reads metadata only
  and answers `done`, `quarantined`, or `pending`. `DocumentPipeline` runs a
  stage only when its checkpoint is pending, so resuming or backfilling records
  no runs for finished work.
- For indexing, "done" is the `embedding_set → vector_collection` lineage edge,
  written in the same transaction as the run's success.
- Dagster is an adapter (`ragforge.orchestration.definitions`, `orchestration`
  extra).
  - Assets are partitioned by document ID; each calls one pipeline stage.
  - Daily partitions select documents by version creation time.
  - Dagster's run ID becomes each stage run's `correlation_id`.
- Retries happen in two layers:
  - Stages keep their own bounded attempts for transient errors.
  - Dagster retries a step only when a transient error escapes those attempts.
  - Permanent errors raise `Failure(allow_retries=False)`.
- Quarantines and skips yield no materialization, so Dagster skips the
  downstream assets instead of failing them.
- PostgreSQL holds the failure history, not Dagster.
  - Migration `0007` gives every run a subject: stage, input type, input ID,
    and document.
  - `GET /pipeline/failures` derives open failures from the latest run per
    subject.
  - CLI and API runs therefore appear alongside Dagster runs.
- Reconciliation is a stage of its own (`reconciliation`).
  - It reports by default and repairs only when asked.
  - It stores every finding in `reconciliation_reports`.
  - Repairs rebuild derived state from authoritative state, and are idempotent:
    - re-index
    - regenerate Silver from Bronze
    - re-read the source for Bronze
    - delete foreign points
    - mark abandoned runs failed
  - It never deletes objects or collections it cannot attribute.
- Purging stale points also deletes their lineage edge, so the checkpoint again
  matches what Qdrant holds.
- The sensor follows `documents.updated_at` with an overlap window, because
  that timestamp is a transaction start time.

## Consequences

- A failed partition resumes at the failed stage, and a repeated backfill is a
  read of metadata.
- The CLI, the API, and Dagster share one pipeline and one history.
- Qdrant can be dropped and rebuilt, and lost Silver objects regenerated, from
  PostgreSQL and Bronze alone.

The costs:

- Checkpoints cover default configurations only.
- Reconciliation compares sizes and payload digests rather than full content.
- Each pass scans every point ID of each collection.
- A deployment needs a Dagster instance and daemon to run the schedules and
  the sensor.
