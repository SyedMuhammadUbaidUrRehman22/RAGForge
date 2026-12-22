# ADR-017: Export one way to Iceberg, with PostgreSQL as the commit point

Status: Accepted

## Context

PostgreSQL holds the current state and garbage-collects what only old versions used
(ADR-015). That is right for a control plane, and leaves two gaps:

- An evaluation records the digest of the corpus it measured (ADR-012). Once documents
  change, nothing can show that corpus again, so an old score cannot be explained.
- Questions over all chunks, runs, and evaluations compete with the pipeline for the
  same database.

Iceberg tables on the existing object storage answer both, with snapshots, schema
evolution, and partitions. They also bring risks. Iceberg commits one table at a time,
while an export writes several. A second store invites code to treat it as a second source
of truth. And PyIceberg 0.12, the only engine here that writes, has no compaction, and
deletes no files when it expires snapshots.

## Decision

- **One direction.** Data flows from PostgreSQL and Silver to Iceberg, never back. The
  export reads in a `REPEATABLE READ, READ ONLY` transaction, lakehouse code writes only
  its own control tables, and no pipeline module may import it. Tests enforce all three.
- **PostgreSQL decides which snapshots count.** A writer changes the Iceberg tables, then
  inserts one `lakehouse_commits` row that names the snapshot of every table, together
  with the ledger of exported records. That transaction is the commit point. The next
  writer sets back a snapshot no commit names. Readers always go through a commit.
- **One writer at a time**, under a session-level advisory lock. The commit goes through
  the connection that holds the lock, so a writer that lost it cannot commit. Iceberg's
  own commit retries are off.
- **A ledger, not a watermark.** `lakehouse_exports` lists the exported records. A
  transaction that commits late with an old timestamp is still found.
- **The Iceberg catalog is in PostgreSQL**, in tables owned by our migrations, so there is
  no further service, and one backup covers the catalog and the commits.
- **State and history.** `documents` and `corpus_sets` mirror the current state and are
  replaced when it changes. The other tables only gain rows, and keep them after
  PostgreSQL has deleted the record.
- **Evaluations pin their corpus.** After an export, the corpus digest is recomputed from
  the lakehouse. When it equals the recorded one, the commit is pinned, and Iceberg tags
  protect its snapshots from expiry until an operator releases it.
- **Additive evolution.** A table version may add optional columns or widen a type,
  nothing else. `evolve` changes metadata only. `backfill` then rewrites one partition per
  commit, so it can stop and resume.
- **DuckDB and dbt validate; Trino is not introduced.** One DuckDB process reads every
  table at the present scale. See the thresholds below.

## When to add Trino

Add it, as a read-only engine on the same catalog, when at least one of these holds:

- a commit no longer fits on the disk of the machine that validates it, or validation
  takes longer than the interval between its runs
- several people or services need SQL at the same time, continuously rather than ad hoc
- data from other systems must be joined with these tables where it lives

The catalog has Iceberg's standard JDBC layout, so Trino can use the tables as they are.
It must read the snapshots named by `lakehouse_commits`, not the latest ones. Writes
stay with RAGForge, because another writer would bypass the commit protocol.

## Alternatives

- *Iceberg as the system of record.* It has no constraints or row-level transactions,
  which every stage relies on.
- *Change data capture into Iceberg.* It would copy table layouts instead of contracts,
  and add Kafka Connect or Flink for a few megabytes a day.
- *A timestamp watermark.* `created_at` is set when a transaction starts, so records that
  commit late would be missed.
- *A REST catalog with multi-table transactions* (Nessie, Polaris, Lakekeeper). It would
  replace our commit row, but add a service with its own state, and still could not commit
  the ledger with it.
- *Copying the corpus at every evaluation.* Simple, but it stores the whole corpus each
  time. Snapshots share unchanged files.
- *Deleting files by age.* Unsafe: old files can belong to pinned snapshots. Maintenance
  deletes only what no remaining snapshot reaches.

## Consequences

The lakehouse can be behind PostgreSQL, but never inconsistent with it: every commit shows
one moment. Losing it loses no pipeline state, only history that PostgreSQL has already
deleted. Exports are serial, and so are maintenance and backfills, because they share the
writer lock. A corpus that existed only between two exports cannot be reproduced; its
evaluation is marked `diverged`. The export asset therefore runs right after the
evaluation in its Dagster job. Backfills and compaction hold one partition in memory.
