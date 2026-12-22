# Lakehouse and analytics (M9)

M9 exports the pipeline's results to Apache Iceberg tables on MinIO. They answer what
PostgreSQL should not have to: which corpus an evaluation measured months ago, how chunking
or failure rates developed, whether the data is consistent as a whole. DuckDB queries the
tables, and dbt models and tests them ([ADR-017](adrs/017-one-way-lakehouse.md)).

The lakehouse is optional. Nothing in the pipeline reads it, and the API and every other
command work without its extra.

## Running it

```powershell
uv sync --extra dev --extra documents --extra lakehouse --locked
docker compose up -d --wait
uv run alembic upgrade head
uv run ragforge lakehouse sync
uv run ragforge lakehouse status
uv run ragforge lakehouse query "SELECT stage, count(*) AS runs FROM pipeline_facts GROUP BY 1"
```

The first `sync` creates the bucket and the tables. Run it again at any time: it exports
what is new, and does nothing when nothing is. With Dagster, enable the
`lakehouse_export_schedule` instead ([orchestration.md](orchestration.md)).

| Command | Effect |
| --- | --- |
| `sync` | Export new records, then pin new evaluations |
| `status` | Latest commit, records waiting, tables to evolve, rows to backfill |
| `commits` | Recent commits with the snapshot, rows, files, and bytes of each table |
| `query "SQL"` | One `SELECT` as of `--commit N`, `--as-of TIME`, or `--evaluation ID` |
| `pins`, `corpus ID`, `release ID` | Past evaluations: list, reproduce, let go |
| `evolve`, `backfill` | Apply a new schema version, then fill it in old rows |
| `validate` | Build the dbt models in a DuckDB file and run the data tests |
| `maintain` | Compact, expire old commits, delete unreferenced files (`--dry-run` reports) |

Results are printed as JSON on standard output, after the log lines. The exit code is 2 for
an error that needs a change, and 1 for failed checks, unavailable storage, or another
lakehouse command that holds the writer lock.

## Who owns what

| | PostgreSQL (control plane) | Iceberg (lakehouse) |
| --- | --- | --- |
| Owns | Identity, current versions, checkpoints, runs, lineage, vectors, postings, and which lakehouse snapshots count | Analytical copies of finished records, and their history |
| Written by | Every stage, in transactions | `ragforge lakehouse` commands only |
| Read by | Every stage, the API, retrieval | Queries, dbt, reproduction of evaluations |
| Deletes | Garbage collection removes sets of old versions | Keeps history; retention removes old snapshots |
| If lost | Restore a backup | Export again; history that PostgreSQL no longer has is gone |

This is enforced, not only documented:

- The export reads in a `REPEATABLE READ, READ ONLY` transaction, so PostgreSQL itself
  refuses a write.
- `tests/unit/test_lakehouse_boundaries.py` fails when a pipeline module imports the
  lakehouse, when a module outside it uses PyIceberg, Arrow, DuckDB, or dbt, or when
  lakehouse code writes a table that is not its own.
- An integration test compares every other PostgreSQL table before and after a sync.
- The API is imported in a test without the extra.

## Tables

All are in the namespace `ragforge`, in the bucket `RAGFORGE_LAKEHOUSE_BUCKET`.

| Table | Kind | One row per | Partition |
| --- | --- | --- | --- |
| `documents` | state | document, with its current version | none |
| `corpus_sets` | state | chunk set, with the indexes that cover it now | none |
| `normalized_documents` | history | Silver artifact, with its text | month of `created_at` |
| `chunks` | history | chunk, with its text and offsets | month of `created_at` |
| `embeddings` | history | chunk and embedding set: model and digests, no vector | month of `created_at` |
| `pipeline_facts` | history | attempt of a finished run | day of `started_at` |
| `evaluation_results` | history | question of an evaluation run | none |

A **state** table mirrors PostgreSQL at the time of the commit, and is replaced only when
its content digest changes. A **history** table only gains rows. Each carries the
`commit_id` that added it and the `record_version` of the schema that wrote it. Use
`documents` and `corpus_sets` to restrict history to the corpus of a moment:

```sql
SELECT d.source_uri, count(*) AS chunks
FROM documents d
JOIN corpus_sets s ON s.version_id = d.current_version_id
JOIN chunks c ON c.chunk_set_id = s.chunk_set_id
WHERE d.lifecycle_state = 'active'
GROUP BY 1 ORDER BY 2 DESC
```

Time partitions follow how the data arrives and how it is asked for, and a month or a day
is the unit of compaction and backfill. State tables and `evaluation_results` are small, so
partitions would only add files. Vectors are left out on purpose: they are large, no query
needs them, and PostgreSQL can rebuild Qdrant without them being copied a third time.

## Commits

Iceberg commits one table at a time, and a sync writes several. One PostgreSQL row makes
them a unit:

```mermaid
sequenceDiagram
    participant W as Writer
    participant P as PostgreSQL
    participant I as Iceberg on MinIO
    W->>P: take the writer lock
    W->>P: read new records in one read-only snapshot
    W->>I: append and replace, one snapshot per table
    W->>P: one transaction: commit row, snapshot of every table, exported records
    W->>P: release the lock
```

| Interrupted | What is left | What happens next |
| --- | --- | --- |
| before the PostgreSQL commit | Iceberg snapshots that no commit names | Readers do not see them. The next writer sets the tables back and exports the records again |
| after it | nothing unfinished | The next sync finds the records in the ledger |

`complete` says whether the commit has everything PostgreSQL had at its `source_time`.
A large first export makes several commits, of which only the last is complete. `--as-of`
and `validate` use complete commits only.

## Reproducing an evaluation

An evaluation records the digest of its corpus. After each sync, `pin_pending` recomputes
that digest from the lakehouse, at the commit that first contains the evaluation and at
the complete commit before it. Only those can show its corpus.

- **pinned**: the digests are equal, which proves the corpus is the same. Iceberg tags
  named `evaluation-<id>` protect every table's snapshot.
- **diverged**: the corpus existed only between two syncs, and cannot be reproduced. To
  avoid it, sync right after an evaluation. The Dagster evaluation job does.
- **released**: an operator gave the snapshots up with `release`.

```powershell
uv run ragforge evaluate-retrieval examples/retrieval/ragforge-docs.jsonl
uv run ragforge lakehouse sync
uv run ragforge lakehouse pins
uv run ragforge lakehouse corpus <evaluation-uuid> --output corpus.jsonl
uv run ragforge lakehouse query --evaluation <evaluation-uuid> "SELECT count(*) FROM documents"
```

`corpus` recomputes the digest each time. It also checks each chunk's own digest, and that
its text is the exact slice of the Silver text. This still works after the documents were
changed or deleted, and their indexes garbage-collected in PostgreSQL. It reproduces the
corpus: the documents, texts, and chunks, and which indexes covered them. Running a vector
query again also needs the embedding model.

## Schema evolution and backfill

Tables are defined in `ragforge.lakehouse.tables`. A new version is one `Evolution` step
that adds optional columns or widens a type. Renaming, dropping, or narrowing is refused,
because old snapshots and queries would break. `normalized_documents` already has a second
version, which added `word_count`.

1. Deploy the code. `sync` now refuses to write, and names the next command. Reading works.
2. `ragforge lakehouse evolve` changes metadata only. Old rows show the new column as null,
   and older commits keep their old columns.
3. `ragforge lakehouse sync` writes new rows with the new column.
4. `ragforge lakehouse backfill` computes the column for old rows from the row itself, and
   rewrites one partition per commit. `--max-partitions 1` does it in steps.
   `record_version` tells which rows are done.

Nothing is dropped, exported again, or copied, and commits made before the backfill still
show the old values.

## Validation with DuckDB and dbt

`ragforge lakehouse validate` loads the latest complete commit into a DuckDB file
(`RAGFORGE_LAKEHOUSE_DUCKDB_PATH`), then runs the dbt project in
`src/ragforge/lakehouse/dbt` on it, without network access or usage statistics. The file
holds the commit's tables in schema `raw` and the models in `main`. If a check fails, the
command exits with 1, prints which checks failed, and records the run as failed. The file is
still written, because it holds the evidence. A load that fails keeps the previous file.

The data tests check each table's keys, required columns, and references, and the
invariants the pipeline promises:

- a chunk's text is the exact slice of its Silver text, and every text matches its SHA-256
- the chunks of a set are numbered without gaps, and their count and tokens match the set
- an embedding set has one row for every chunk of its chunk set
- attempts of a run are numbered without gaps, and only the last one can have succeeded
- an evaluation has a row for every question, with metrics between 0 and 1

The models are tables in the same file, for reports:

| Model | One row per |
| --- | --- |
| `corpus_documents` | active document: title, size, chunk sets, and whether indexes cover it |
| `chunking_profile` | chunking configuration: chunk counts, sizes, and overlap |
| `embedding_coverage` | embedding model: share of the current corpus it covers |
| `stage_daily` | day and stage: runs, failures, retries, durations, bytes |
| `retrieval_quality` | evaluation run: mean metrics, and the change since the previous comparable run |

```powershell
uv run ragforge lakehouse validate
uv run python -c "import duckdb; duckdb.connect('data/ragforge-analytics.duckdb', read_only=True).sql('FROM stage_daily').show()"
```

Close the file before the next validation: Windows does not replace a file that is open.

## Compaction, retention, and cleanup

`ragforge lakehouse maintain` does three things, each safe to repeat:

1. **Compact.** A partition with at least `RAGFORGE_LAKEHOUSE_COMPACTION_MIN_FILES` (8)
   files under half the target size (128 MiB) is rewritten. Rows do not change.
2. **Expire.** Commits older than `RAGFORGE_LAKEHOUSE_RETENTION_SECONDS` (30 days) are
   marked expired in PostgreSQL, and then their snapshots are expired. The latest commit,
   the one `--as-of` the cutoff needs, and those of pinned or not yet examined
   evaluations are kept.
3. **Delete files.** PyIceberg expires metadata only. Maintenance deletes the files under a
   table's location that no remaining snapshot reaches, once they are older than
   `RAGFORGE_LAKEHOUSE_ORPHAN_GRACE_SECONDS` (one day). If a file that should exist is
   missing, it deletes nothing and fails. Every table has a location of its own, so files of
   another database in the same bucket are counted as `unknown_objects` and never deleted.

Compaction adds files before retention removes the old ones, so storage shrinks only after
the retention period. `--dry-run` reports what a run would do and changes nothing.

## Failure and replay

| Failure | Behaviour | Recovery |
| --- | --- | --- |
| Storage or database unavailable, or another writer holds the lock | Retried with backoff; the attempt is recorded | Run the command again |
| Process killed at any point | See [Commits](#commits) | Run the command again |
| A Silver artifact is missing or damaged | Everything else is exported, then the run fails and names it | `ragforge reconcile --repair`, then `sync` |
| Schema behind the code | Writes are refused before any change | `ragforge lakehouse evolve` |
| A data check fails | The run fails, and the DuckDB file is kept | [Runbook](runbooks/lakehouse.md) |
| A table is missing, or replaced by another | Every write and read of it fails with an integrity error | [Runbook](runbooks/lakehouse.md) |

Every command is recorded in `pipeline_runs` with its attempts and its correlation ID,
under the stages `lakehouse_sync`, `lakehouse_evolution`, `lakehouse_backfill`,
`lakehouse_maintenance`, and `lakehouse_validation`. These runs are left out of
`pipeline_facts`, because otherwise every sync would create work for the next one. Metrics and
alerts are in [observability.md](observability.md).

## Limitations

- The lakehouse shows what the last sync exported. Records that PostgreSQL deletes before any
  sync are not in it. Garbage collection deletes only embedding sets and index entries, so sync
  more often than the garbage retention.
- `corpus` proves which chunk sets were evaluated by the digest in PostgreSQL. It checks their
  contents by digests that are themselves stored in Iceberg.
- A pin can point to the commit before the one that exported the evaluation. A query with
  `--evaluation` then shows the corpus, but not that evaluation's own results.
- `--as-of` returns the newest commit that shows PostgreSQL at that time. After a backfill that
  is the backfilled one; `--commit` still reads the older one.
- A batch of a sync, a partition in a backfill or compaction, and the result of a query must
  each fit in memory. `evaluation_results` is one partition.
- Compaction does not reduce storage until the older commits expire, and a query that reads a
  commit while maintenance expires it can fail.
- Maintenance trusts its own database about which files are in use. Never run lakehouse
  commands on a second copy of the database: it points at the same tables, and files that the
  original wrote after the backup look unreferenced to it. The
  [runbook](runbooks/lakehouse.md) says how to detach a copy.
- Only RAGForge may write the tables. Other engines can read them, but must go by the
  snapshots in `lakehouse_commit_tables`, not by the latest ones.
