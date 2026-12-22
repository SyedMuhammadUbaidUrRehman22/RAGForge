"""Compaction, snapshot retention, and removal of files that nothing references.

One maintenance run does three steps in this order. Each can be repeated after a crash at any
point, because what is left to do is always derived from what is stored.

1. Compaction rewrites the partitions of history tables that collected many small files, one
   commit per table. It keeps every row with its `commit_id` and `record_version`, and reads the
   rewrite back before it commits it.
2. Retention decides in PostgreSQL first: commits that nothing needs get `expired_at`, so no
   reader picks a commit whose snapshots are about to go. Only then are the snapshots that no
   unexpired commit names removed from the tables.
3. Expiring a snapshot deletes no file, so the last step lists each table's location and deletes
   what the table's metadata no longer reaches. A file younger than the grace period stays,
   because a writer that lost its lock may still be uploading. A table that misses a file it
   references is damaged, and then nothing at all is deleted.

Retention and removal hold the writer lock. The lock is a PostgreSQL session, so it is checked
again before every change to a table or the bucket.

Only objects under the location of a table that this catalog knows are ever deleted, and every
table has a location of its own. Files of other tables in the same bucket, for example those of
another database or of a control plane that was reset, are counted and never deleted.
"""

import math
import re
import time
from collections.abc import Callable, Iterator, Sequence, Set
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

import pyarrow as pa
import structlog
from minio.datatypes import Object
from minio.deleteobjects import DeleteObject
from pydantic import BaseModel
from pyiceberg.table import Table
from pyiceberg.table.refs import MAIN_BRANCH
from sqlalchemy import Connection, text

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError
from ragforge.lakehouse import extract
from ragforge.lakehouse.errors import LakehouseUnavailableError
from ragforge.lakehouse.store import (
    EVALUATION_TAG,
    NAMESPACE,
    Lakehouse,
    PartitionFiles,
    head_commit,
    table_operation,
)
from ragforge.observability import observe_object
from ragforge.processing.stage import Outcome, run_stage, succeed
from ragforge.storage.objects import split_uri
from ragforge.storage.runs import RunSubject

STAGE = "lakehouse_maintenance"
_EVALUATION_TAG = re.compile(EVALUATION_TAG + r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
logger = structlog.get_logger()


class CompactedPartition(BaseModel):
    table: str
    partition: str
    files_before: int
    files_after: int
    rows: int


class MaintenanceReport(BaseModel):
    run_id: UUID | None
    """None for a dry run, which records nothing."""
    dry_run: bool
    outcome: Literal["created", "unchanged"]
    compacted: list[CompactedPartition]
    """In a dry run: what would be compacted, with `files_after` estimated."""
    expired_commits: list[int]
    expired_snapshots: dict[str, int]
    deleted_files: int
    deleted_bytes: int
    unknown_objects: int
    """Objects in the bucket outside every known table's location. They are never deleted."""


@dataclass(frozen=True)
class CommitAge:
    """What retention needs to know about a lakehouse commit."""

    commit_id: int
    complete: bool
    source_time: datetime
    created_at: datetime
    expired: bool = False


def commits_to_expire(
    commits: Sequence[CommitAge], cutoff: datetime, pinned: Set[int], exporting: Set[int]
) -> list[int]:
    """IDs of the unexpired commits that nothing needs, oldest first.

    Kept are the latest commit; commits that read PostgreSQL or were made at or after `cutoff`;
    the newest complete commit that shows PostgreSQL at or before `cutoff`, which answers
    "as of then"; the `pinned` commits; and for every commit in `exporting`, which exported an
    evaluation that has no pin yet, the commits among which its corpus can be found.
    """

    if not commits:
        return []
    live = sorted((c for c in commits if not c.expired), key=lambda c: c.commit_id)
    complete = [c.commit_id for c in live if c.complete]
    keep = {max(c.commit_id for c in commits), *pinned}
    keep.update(c.commit_id for c in live if max(c.source_time, c.created_at) >= cutoff)
    as_of = [c.commit_id for c in live if c.complete and c.source_time <= cutoff]
    keep.update(as_of[-1:])
    for exported in exporting:
        keep.add(exported)
        keep.update([number for number in complete if number < exported][-1:])
        keep.update([number for number in complete if number > exported][:1])
    return [c.commit_id for c in live if c.commit_id not in keep]


@dataclass(frozen=True)
class _History:
    """The control plane's view of the commits, read in one transaction."""

    now: datetime
    head: LakehouseCommit | None
    commits: list[CommitAge]
    named: dict[int, dict[str, tuple[UUID, int]]]
    """Per unexpired commit and table: the table's UUID and the snapshot the commit names."""
    pinned: dict[UUID, int]
    """Pinned evaluations with their commit."""
    exporting: set[int]

    def expirable(self, commits: Sequence[CommitAge], retention_seconds: int) -> list[int]:
        cutoff = self.now - timedelta(seconds=retention_seconds)
        return commits_to_expire(commits, cutoff, set(self.pinned.values()), self.exporting)

    def snapshots(self, table: str, without: Set[int] = frozenset()) -> set[tuple[UUID, int]]:
        """Snapshots of a table that the unexpired commits other than `without` name."""

        return {
            tables[table]
            for commit, tables in self.named.items()
            if commit not in without and table in tables
        }


@dataclass
class _Done:
    """What a run did, over all of its attempts; in a dry run, what it would do."""

    compacted: list[CompactedPartition] = field(default_factory=list)
    expired_commits: list[int] = field(default_factory=list)
    expired_snapshots: dict[str, int] = field(default_factory=dict)
    removed_tags: int = 0
    deleted_files: int = 0
    deleted_bytes: int = 0
    unknown_objects: int = 0

    @property
    def outcome(self) -> Literal["created", "unchanged"]:
        changes = (
            self.compacted,
            self.expired_commits,
            self.expired_snapshots,
            self.removed_tags,
            self.deleted_files,
        )
        return "created" if any(changes) else "unchanged"

    def report(self, run_id: UUID | None) -> MaintenanceReport:
        return MaintenanceReport(
            run_id=run_id,
            dry_run=run_id is None,
            outcome=self.outcome,
            compacted=self.compacted,
            expired_commits=self.expired_commits,
            expired_snapshots=self.expired_snapshots,
            deleted_files=self.deleted_files,
            deleted_bytes=self.deleted_bytes,
            unknown_objects=self.unknown_objects,
        )


class LakehouseMaintenance:
    def __init__(self, lakehouse: Lakehouse, sleep: Callable[[float], None] = time.sleep) -> None:
        self.lakehouse = lakehouse
        self.settings = lakehouse.settings
        self._sleep = sleep

    def maintain(
        self, dry_run: bool = False, correlation_id: UUID | None = None
    ) -> MaintenanceReport:
        """Compact small files, expire what retention no longer needs, and delete its files.

        A dry run takes no lock and writes nothing. It lists only the files that nothing
        references already, not those that compaction and expiry would leave behind, and it
        counts no snapshot that compaction would create and expire again.
        """

        if dry_run:
            return self._preview().report(None)
        done = _Done()

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            self._compact(run, done)
            self._expire(run, done)
            self._remove_unreferenced(done)
            with self.lakehouse.engine.begin() as connection:
                succeed(connection, run, attempt_id, started, done.outcome, done.deleted_bytes)
            return done.outcome

        finished = run_stage(
            self.lakehouse.engine,
            STAGE,
            attempt,
            max_attempts=self.settings.lakehouse_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self._sleep,
            correlation_id=correlation_id,
            subject=RunSubject("corpus", "lakehouse"),
            context={},
        )
        return done.report(finished.run_id)

    def _preview(self) -> _Done:
        done = _Done()
        head = self.lakehouse.head()
        if head is not None:
            for name in self._compaction_candidates(head):
                for part, rows, expected in self._rewrites(head, name):
                    done.compacted.append(_compacted(name, part, rows, expected))
        with extract.snapshot(self.lakehouse.engine) as (connection, _):
            history = _read_history(connection)
        unreferenced, done.unknown_objects = self._survey(history)
        for objects in unreferenced.values():
            done.deleted_files += len(objects)
            done.deleted_bytes += sum(item.size or 0 for item in objects)
        if history.head is not None:
            self._preview_expiry(history, history.head, done)
        return done

    def _preview_expiry(self, history: _History, head: LakehouseCommit, done: _Done) -> None:
        # Compaction adds a commit per table, which moves the head and so changes what is kept.
        compacted = list(dict.fromkeys(entry.table for entry in done.compacted))
        made = history.now - timedelta(microseconds=1)
        added = [
            CommitAge(head.commit_id + number, head.complete, head.source_time, made)
            for number in range(1, len(compacted) + 1)
        ]
        expired = set(
            history.expirable(history.commits + added, self.settings.lakehouse_retention_seconds)
        )
        done.expired_commits = sorted(number for number in expired if number <= head.commit_id)
        for name in self.lakehouse.definitions:
            recorded = head.tables.get(name)
            if recorded is None:
                continue
            named = {snapshot for _, snapshot in history.snapshots(name, expired)}
            current: int | None = recorded.snapshot_id
            if name in compacted:
                # A kept commit of an earlier table's compaction still names the old snapshot.
                earlier = added[: compacted.index(name)]
                if all(commit.commit_id in expired for commit in earlier):
                    current = None
            stale, snapshots = _table_expiry(
                self.lakehouse.table(name), named, current, history.pinned.keys()
            )
            done.removed_tags += len(stale)
            if snapshots:
                done.expired_snapshots[name] = len(snapshots)

    # Compaction -------------------------------------------------------------------------

    def _small_partitions(self, commit: LakehouseCommit, name: str) -> list[PartitionFiles]:
        minimum = self.settings.lakehouse_compaction_min_files
        return [
            part for part in self.lakehouse.partitions(commit, name) if part.small_files >= minimum
        ]

    def _compaction_candidates(self, commit: LakehouseCommit) -> list[str]:
        """History tables with a partition that has many small files and can be written."""

        found = []
        for name, definition in self.lakehouse.definitions.items():
            state = commit.tables.get(name)
            if definition.kind != "history" or state is None:
                continue
            if not self._small_partitions(commit, name):
                continue
            if state.schema_version != definition.version:
                logger.warning(
                    "lakehouse_compaction_skipped",
                    table=name,
                    schema_version=state.schema_version,
                    code_version=definition.version,
                )
                continue
            found.append(name)
        return found

    def _rewrites(
        self, commit: LakehouseCommit, name: str
    ) -> Iterator[tuple[PartitionFiles, pa.Table, int]]:
        """Partitions worth rewriting, with their rows and the number of files to expect.

        The writer sizes files by their rows in memory, which compress well, so the files of a
        large partition all count as small however often it is rewritten. A rewrite is worth it
        only if it removes as many files as merging the minimum number into one would.
        """

        minimum = self.settings.lakehouse_compaction_min_files
        for part in self._small_partitions(commit, name):
            rows = self.lakehouse.read(commit, name, part.where)
            expected = max(1, math.ceil(rows.nbytes / self.settings.lakehouse_target_file_bytes))
            if part.files - expected >= minimum - 1:
                yield part, rows, expected

    def _compact(self, run: UUID, done: _Done) -> None:
        head = self.lakehouse.head()
        if head is None:
            return
        for name in self._compaction_candidates(head):
            rewritten: list[CompactedPartition] = []
            with self.lakehouse.write("compact", run) as session:
                assert session.head is not None
                for part, rows, _ in self._rewrites(session.head, name):
                    session.replace_rows(name, rows, part.where)
                    files = self._verify_rewrite(session.tables[name], name, part, rows)
                    rewritten.append(_compacted(name, part, rows, files))
                if rewritten:
                    session.commit()
            done.compacted.extend(rewritten)
        logger.info(
            "lakehouse_compacted",
            partitions=len(done.compacted),
            files_before=sum(entry.files_before for entry in done.compacted),
            files_after=sum(entry.files_after for entry in done.compacted),
        )

    def _verify_rewrite(self, table: Table, name: str, part: PartitionFiles, rows: pa.Table) -> int:
        """Prove that a rewritten partition holds the same rows; returns its number of files.

        Once the old snapshots expire, the rewrite is the only copy of these rows.
        """

        snapshot = table.current_snapshot()
        assert snapshot is not None
        scan = table.scan(row_filter=part.where, snapshot_id=snapshot.snapshot_id)
        with table_operation("scan", name):
            found = scan.to_arrow()
            files = len(list(scan.plan_files()))
        definition = self.lakehouse.definitions[name]
        if extract.content_digest(definition, found) != extract.content_digest(definition, rows):
            raise ArtifactIntegrityError(
                f"compaction changed the rows of lakehouse table {name} partition {part.label}"
            )
        return files

    # Retention --------------------------------------------------------------------------

    def _expire(self, run: UUID, done: _Done) -> None:
        if self.lakehouse.head() is None:
            return
        # A writer that crashed leaves tables ahead of the head commit. Opening a session sets
        # them back, so those snapshots can expire now and not only after the next sync.
        with self.lakehouse.write("compact", run):
            pass
        with self.lakehouse.exclusive() as connection:
            with connection.begin():
                history = _read_history(connection)
                expired = history.expirable(
                    history.commits, self.settings.lakehouse_retention_seconds
                )
                connection.execute(
                    text(
                        "UPDATE lakehouse_commits SET expired_at = now() "
                        "WHERE commit_id = ANY(:ids)"
                    ),
                    {"ids": expired},
                )
            done.expired_commits.extend(expired)
            assert history.head is not None
            for name in self.lakehouse.definitions:
                recorded = history.head.tables.get(name)
                if recorded is None:
                    continue
                named = {snapshot for _, snapshot in history.snapshots(name, set(expired))}
                self._expire_table(
                    connection, name, recorded.snapshot_id, named, history.pinned.keys(), done
                )
        logger.info(
            "lakehouse_expired",
            commits=len(done.expired_commits),
            snapshots=sum(done.expired_snapshots.values()),
            tags=done.removed_tags,
        )

    def _expire_table(
        self,
        connection: Connection,
        name: str,
        recorded: int,
        named: set[int],
        pinned: Set[UUID],
        done: _Done,
    ) -> None:
        table = self.lakehouse.table(name)
        current = table.current_snapshot()
        if current is None or current.snapshot_id != recorded:
            # Another writer crashed after the tables were set back. Leave this one alone.
            logger.warning("lakehouse_expiry_skipped", table=name)
            return
        stale, snapshots = _table_expiry(table, named, recorded, pinned)
        if stale:
            _confirm_lock(connection)
            with table_operation("untag", name):
                changes = table.manage_snapshots()
                for tag in stale:
                    changes.remove_tag(tag)
                changes.commit()
            done.removed_tags += len(stale)
        if snapshots:
            _confirm_lock(connection)
            with table_operation("expire", name):
                table.maintenance.expire_snapshots().by_ids(snapshots).commit()
            done.expired_snapshots[name] = done.expired_snapshots.get(name, 0) + len(snapshots)

    # Unreferenced files -----------------------------------------------------------------

    def _survey(self, history: _History) -> tuple[dict[str, list[Object]], int]:
        """Per table the objects to delete, and the number of objects outside every table.

        Raises `ArtifactIntegrityError` if any table misses a snapshot that an unexpired commit
        names, or a file that its metadata references.
        """

        tables: dict[str, Table] = {}
        for name in self.lakehouse.definitions:
            with table_operation("load", name):
                if self.lakehouse.catalog.table_exists((NAMESPACE, name)):
                    tables[name] = self.lakehouse.table(name)
        for name in self.lakehouse.definitions:
            table = tables.get(name)
            for table_uuid, snapshot in history.snapshots(name):
                if (
                    table is None
                    or table.metadata.table_uuid != table_uuid
                    or table.metadata.snapshot_by_id(snapshot) is None
                ):
                    raise ArtifactIntegrityError(
                        f"lakehouse table {name} no longer has a snapshot that a commit names"
                    )
        # Listed after the metadata was loaded, so that every file it references is in it.
        listing = self._list_objects()
        bucket = self.settings.lakehouse_bucket
        referenced: set[str] = set()
        for name, table in tables.items():
            with table_operation("inspect", name):
                referenced |= _referenced_keys(name, table, bucket, listing.keys())
        prefixes = {
            name: split_uri(table.location())[1].rstrip("/") + "/" for name, table in tables.items()
        }
        newest = datetime.now(UTC) - timedelta(seconds=self.settings.lakehouse_orphan_grace_seconds)
        unreferenced: dict[str, list[Object]] = {}
        unknown = 0
        for key, item in listing.items():
            owner = next(
                (name for name, prefix in prefixes.items() if key.startswith(prefix)), None
            )
            if owner is None:
                unknown += 1
                continue
            assert item.last_modified is not None
            if key not in referenced and item.last_modified <= newest:
                unreferenced.setdefault(owner, []).append(item)
        return unreferenced, unknown

    def _list_objects(self) -> dict[str, Object]:
        bucket = self.settings.lakehouse_bucket
        client = self.lakehouse.objects
        with observe_object("bucket_exists", bucket):
            exists = client.bucket_exists(bucket)
        if not exists:
            return {}
        with observe_object("list", bucket):
            return {
                str(item.object_name): item for item in client.list_objects(bucket, recursive=True)
            }

    def _remove_unreferenced(self, done: _Done) -> None:
        with self.lakehouse.exclusive() as connection:
            with connection.begin():
                history = _read_history(connection)
            unreferenced, done.unknown_objects = self._survey(history)
            for name, objects in unreferenced.items():
                _confirm_lock(connection)
                self._remove(name, objects)
                done.deleted_files += len(objects)
                done.deleted_bytes += sum(item.size or 0 for item in objects)
        logger.info(
            "lakehouse_files_removed",
            files=done.deleted_files,
            bytes=done.deleted_bytes,
            unknown_objects=done.unknown_objects,
        )

    def _remove(self, name: str, objects: Sequence[Object]) -> None:
        bucket = self.settings.lakehouse_bucket
        with observe_object("remove", bucket):
            # The client sends batches of 1000, and only as its errors are read.
            errors = list(
                self.lakehouse.objects.remove_objects(
                    bucket, (DeleteObject(str(item.object_name)) for item in objects)
                )
            )
        if errors:
            raise LakehouseUnavailableError(
                f"object storage did not delete {len(errors)} files of lakehouse table {name}: "
                f"{errors[0].code}"
            )


def _compacted(name: str, part: PartitionFiles, rows: pa.Table, files: int) -> CompactedPartition:
    return CompactedPartition(
        table=name,
        partition=part.label,
        files_before=part.files,
        files_after=files,
        rows=rows.num_rows,
    )


def _read_history(connection: Connection) -> _History:
    """Read the commits and what protects them, in the caller's transaction."""

    now = connection.scalar(text("SELECT now()"))
    assert isinstance(now, datetime)
    commits = [
        CommitAge(**row)
        for row in connection.execute(
            text(
                "SELECT commit_id, complete, source_time, created_at, "
                "expired_at IS NOT NULL AS expired FROM lakehouse_commits"
            )
        ).mappings()
    ]
    named: dict[int, dict[str, tuple[UUID, int]]] = {}
    for row in connection.execute(
        text(
            "SELECT t.commit_id, t.table_name, t.table_uuid, t.snapshot_id "
            "FROM lakehouse_commit_tables t JOIN lakehouse_commits c USING (commit_id) "
            "WHERE c.expired_at IS NULL"
        )
    ):
        named.setdefault(row.commit_id, {})[row.table_name] = (row.table_uuid, row.snapshot_id)
    pinned = {
        row.evaluation_run_id: row.commit_id
        for row in connection.execute(
            text(
                "SELECT evaluation_run_id, commit_id FROM lakehouse_evaluation_pins "
                "WHERE status = 'pinned'"
            )
        )
    }
    exporting = set(
        connection.scalars(
            text(
                "SELECT DISTINCT commit_id FROM lakehouse_exports x "
                "WHERE x.table_name = 'evaluation_results' AND NOT EXISTS ("
                "SELECT 1 FROM lakehouse_evaluation_pins p "
                "WHERE p.evaluation_run_id = x.entity_id)"
            )
        )
    )
    return _History(now, head_commit(connection), commits, named, pinned, exporting)


def _table_expiry(
    table: Table, named: set[int], current: int | None, pinned: Set[UUID]
) -> tuple[list[str], list[int]]:
    """The evaluation tags that no pin backs, and the snapshots that nothing needs.

    PostgreSQL is the truth about pins: a tag only protects what a pinned row asks for.
    """

    backed = {f"{EVALUATION_TAG}{evaluation}" for evaluation in pinned}
    refs = table.metadata.refs
    stale = [name for name in refs if _EVALUATION_TAG.fullmatch(name) and name not in backed]
    # The main branch is the current snapshot, which the caller states.
    held = {
        ref.snapshot_id for name, ref in refs.items() if name not in stale and name != MAIN_BRANCH
    }
    needed = named | held | {current}
    return stale, [s.snapshot_id for s in table.metadata.snapshots if s.snapshot_id not in needed]


def _referenced_keys(name: str, table: Table, bucket: str, existing: Set[str]) -> set[str]:
    """Keys of every file that the table's metadata reaches. Each of them must exist."""

    found: set[str] = set()

    def require(location: str) -> None:
        key = location.removeprefix(f"s3://{bucket}/")
        if key == location or key not in existing:
            raise ArtifactIntegrityError(
                f"lakehouse table {name} is missing a file it references: {location}"
            )
        found.add(key)

    metadata = table.metadata
    require(table.metadata_location)
    for entry in metadata.metadata_log:
        require(entry.metadata_file)
    for statistics in (*metadata.statistics, *metadata.partition_statistics):
        require(statistics.statistics_path)
    read: set[str] = set()
    for snapshot in metadata.snapshots:
        require(snapshot.manifest_list)
        for manifest in snapshot.manifests(table.io):
            if manifest.manifest_path in read:
                continue
            read.add(manifest.manifest_path)
            require(manifest.manifest_path)
            # A deleted entry names a file that an older snapshot may still hold; that snapshot,
            # if it remains, lists it as live.
            for file in manifest.fetch_manifest_entry(table.io, discard_deleted=True):
                require(file.data_file.file_path)
    return found


def _confirm_lock(connection: Connection) -> None:
    """A lost connection no longer holds the writer lock: fail before changing anything."""

    with connection.begin():
        connection.execute(text("SELECT 1"))
