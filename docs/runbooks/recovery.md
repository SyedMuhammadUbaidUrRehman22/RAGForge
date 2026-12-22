# Restore, reindex, replay, and backfill

What to do after data was lost or work was missed. PostgreSQL and Bronze are the systems of record;
everything else is rebuilt from them (ADR-001). `ragforge demo run` rehearses most of this page
([showcase.md](../showcase.md)).

| Lost or missed | Do this |
| --- | --- |
| Points or a whole Qdrant collection | [Reindex](#reindex) |
| Silver artifacts, lexical postings | [Reconcile](#reconcile) |
| Runs left `running` by a crash | [Reconcile](#reconcile) |
| Documents that some stage never finished | [Backfill](#backfill) |
| Events a consumer gave up on | [Replay](#replay) |
| Bronze objects | [Restore](#restore) |
| PostgreSQL | [Restore](#restore) |

## Reconcile

Always look first, then repair, then look again. The last pass must find nothing:

```powershell
uv run ragforge reconcile
uv run ragforge reconcile --repair
uv run ragforge reconcile
```

`--check vectors` (or `objects`, `lexical`, `runs`) limits a pass. A run counts as abandoned after
`RAGFORGE_ABANDONED_RUN_SECONDS` (6 hours). After a crash you do not have to wait: when no worker is
running, pass `--abandoned-after 0`. Orphan objects and unknown collections are reported and never
deleted.

## Reindex

Qdrant holds nothing that PostgreSQL does not. After losing one collection or the whole volume:

```powershell
docker compose up -d --wait qdrant
uv run ragforge reconcile --check vectors --repair
uv run ragforge models list        # the serving model: pending 0
```

No text is embedded again. The vectors are read from PostgreSQL and verified against their digests.
Until the pass ends, vector and hybrid search miss documents or answer 503; `--method bm25` works.

## Backfill

A backfill runs what is missing and skips what is finished, so it is safe to repeat and to run next to
the event consumers or Dagster:

```powershell
uv run ragforge backfill --all
uv run ragforge backfill --date 2026-12-18
uv run ragforge backfill --all --stage embedding --stage indexing
uv run ragforge failures           # what still fails, with attempt counts
```

`--refresh-sources` also reads filesystem sources again and picks up changed files.

## Replay

Dead letters are events a consumer gave up on after its retries. Fix the cause first, then replay them
to that consumer only:

```powershell
uv run ragforge events dead-letters --limit 20
uv run ragforge events replay --consumer embedding --note "model server is back"
uv run ragforge events status
```

Replays are idempotent. When the broker's data is gone, no document is: `ragforge backfill --all`
finishes the work without events. See [event-delivery.md](event-delivery.md).

## Restore

**Bronze** (MinIO). `ragforge reconcile --check objects --repair` puts an original back when its file is
still at its source with the recorded digest. Otherwise restore the bucket from a backup. A
finding that stays `repairable: false` means that original is gone; the document's processed data
still works, but can never be parsed again.

**PostgreSQL.** RAGForge takes no backups itself. Take them with PostgreSQL's tools, together with the
Bronze bucket:

```powershell
docker compose exec postgres pg_dump -U ragforge -d ragforge -Fc -f /tmp/ragforge.dump
docker compose cp postgres:/tmp/ragforge.dump .
```

To restore, stop the API, workers, relay, and Dagster, and restore into an empty database:

```powershell
docker compose cp ragforge.dump postgres:/tmp/ragforge.dump
docker compose exec postgres createdb -U ragforge ragforge_restored
docker compose exec postgres pg_restore -U ragforge -d ragforge_restored --exit-on-error /tmp/ragforge.dump
$env:RAGFORGE_DATABASE_URL = "postgresql+psycopg://ragforge:ragforge_dev@localhost:5432/ragforge_restored"
uv run alembic upgrade head
uv run ragforge reconcile --repair --abandoned-after 0
uv run ragforge backfill --all --refresh-sources
uv run ragforge reconcile --repair
uv run ragforge models list        # the serving model: pending 0
```

The other stores are now newer than PostgreSQL. The first pass deletes points PostgreSQL does not
know and restores missing ones. It exits 1 when it reports objects written after the backup as
orphans. They are never deleted, and are used again when their documents are ingested again. The
backfill picks up changed files, and the last pass removes the points of the versions they
replaced. Files and uploads that were new after the backup are unknown now, so ingest or upload
them again. The lakehouse has a section of its own in
[lakehouse.md](lakehouse.md).
