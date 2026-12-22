"""The Iceberg tables and the commit protocol that keeps them consistent with PostgreSQL.

Iceberg commits one table at a time, but one sync writes several, and a crash can leave some
of them ahead. PostgreSQL therefore decides which snapshots count: a writer changes the Iceberg
tables first and then inserts one `lakehouse_commits` row that names the snapshot of every
table, in the same transaction as the ledger of exported records. That row is the commit
point.

- Before it, nothing happened. The next writer finds tables whose current snapshot is not the
  recorded one and sets them back, so an interrupted write leaves no rows behind and its
  records are exported again. Readers go through a commit and never see the difference.
- After it, everything happened, and a re-run exports nothing twice.

Writers are serialized by an advisory lock held on one PostgreSQL connection, and the commit
row is inserted through that same connection: a writer that lost its lock has lost its
connection, so it cannot commit. Iceberg's own optimistic retries are disabled, because
retrying an append on top of another writer's snapshot would bypass this protocol.
"""

import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pyarrow as pa
import structlog
from minio import Minio
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.exceptions import CommitFailedException
from pyiceberg.expressions import AlwaysTrue, BooleanExpression
from pyiceberg.expressions.parser import parse
from pyiceberg.table import DataScan, Table
from pyiceberg.table.snapshots import Snapshot
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import LakehouseCommit, LakehouseOperation, LakehouseTableState
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.lakehouse.errors import LakehouseUnavailableError
from ragforge.lakehouse.tables import (
    COMMIT_COLUMN,
    TABLES,
    VERSION_COLUMN,
    Evolution,
    TableDefinition,
)
from ragforge.observability import observe_lakehouse
from ragforge.storage.database import make_engine
from ragforge.storage.objects import ensure_bucket, make_client

CATALOG = "ragforge"
NAMESPACE = "ragforge"
VERSION_PROPERTY = "ragforge.schema-version"
EVALUATION_TAG = "evaluation-"
"""A pinned commit's snapshots carry the Iceberg tag `evaluation-<evaluation_run_id>`."""
CREATE_WORKERS = 4  # below the connection pool's size: each creation uses a connection
# The key includes the schema because advisory locks are shared by the whole database.
_LOCK_KEY = "hashtextextended('ragforge.lakehouse:' || current_schema(), 0)"
_COMMIT_COLUMNS = "commit_id, run_id, operation, complete, source_time, created_at, expired_at"
logger = structlog.get_logger()


class ControlPlaneCatalog(SqlCatalog):
    """PyIceberg's SQL catalog on the control plane's engine, in tables migration 0010 owns."""

    def __init__(self, engine: Engine, properties: Mapping[str, str]) -> None:
        self._control_plane = engine
        super().__init__(CATALOG, uri="postgresql+psycopg://", **properties)

    def _init_catalog(self) -> None:
        # The tables exist and have the V1 schema, so there is nothing to probe or create.
        self.engine.dispose()
        self.engine = self._control_plane
        self._schema_version = "v1"


def catalog_properties(settings: Settings) -> dict[str, str]:
    """File access for the catalog. Holds the storage secret, so never log or store it."""

    scheme = "https" if settings.minio_secure else "http"
    return {
        "warehouse": f"s3://{settings.lakehouse_bucket}",
        "py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO",
        "s3.endpoint": f"{scheme}://{settings.minio_endpoint}",
        "s3.access-key-id": settings.minio_access_key,
        "s3.secret-access-key": settings.minio_secret_key.get_secret_value(),
        "s3.region": "us-east-1",
        "s3.connect-timeout": "10",
        "s3.request-timeout": "60",
    }


@contextmanager
def table_operation(operation: str, table: str) -> Iterator[None]:
    """Metrics and a span around an Iceberg operation, with its errors translated."""

    with observe_lakehouse(operation, table):
        try:
            yield
        except CommitFailedException as error:
            raise LakehouseUnavailableError(
                f"another writer changed lakehouse table {table}"
            ) from error
        except FileNotFoundError as error:
            raise ArtifactIntegrityError(f"a file of lakehouse table {table} is missing") from error
        except ConnectionError:
            raise
        except OSError as error:  # how pyarrow reports every object-storage failure
            raise LakehouseUnavailableError(
                f"object storage failed for lakehouse table {table}"
            ) from error


@dataclass(frozen=True)
class PartitionFiles:
    """The live data files of one partition, and the filter that selects exactly its rows."""

    label: str
    """`2026-12`, `2026-12-22`, or `all` for an unpartitioned table."""
    where: BooleanExpression
    files: int
    rows: int
    bytes: int
    small_files: int
    """Files under half the target size."""


class Lakehouse:
    """Read access through commits, and write access through `write`."""

    def __init__(
        self,
        engine: Engine,
        objects: Minio,
        settings: Settings,
        definitions: Sequence[TableDefinition] = TABLES,
    ) -> None:
        self.engine = engine
        self.objects = objects
        self.settings = settings
        self.definitions = {definition.name: definition for definition in definitions}
        self.catalog = ControlPlaneCatalog(engine, catalog_properties(settings))

    @classmethod
    def from_settings(cls, settings: Settings) -> "Lakehouse":
        return cls(make_engine(settings), make_client(settings), settings)

    # Commits ----------------------------------------------------------------------------

    def head(self) -> LakehouseCommit | None:
        """The latest commit, or None before the first one."""

        with self.engine.connect() as connection:
            return head_commit(connection)

    def commit(self, commit_id: int) -> LakehouseCommit:
        with self.engine.connect() as connection:
            found = _commits(connection, "WHERE commit_id = :id", {"id": commit_id})
        if not found:
            raise NotFoundError("Lakehouse commit", commit_id)
        return found[0]

    def commits(self, limit: int = 50) -> list[LakehouseCommit]:
        """The latest commits, newest first, including ones retention expired."""

        with self.engine.connect() as connection:
            return _commits(connection, "ORDER BY commit_id DESC LIMIT :limit", {"limit": limit})

    def commit_as_of(self, moment: datetime) -> LakehouseCommit:
        """The newest complete commit that shows PostgreSQL at or before `moment`."""

        with self.engine.connect() as connection:
            found = _commits(
                connection,
                "WHERE complete AND expired_at IS NULL AND source_time <= :moment "
                "ORDER BY commit_id DESC LIMIT 1",
                {"moment": moment},
            )
        if not found:
            raise NotFoundError("Lakehouse commit as of that time", moment.isoformat())
        return found[0]

    # Reading ----------------------------------------------------------------------------

    def table(self, name: str) -> Table:
        """The live Iceberg table. Read through `scan`, which goes by a commit instead."""

        with table_operation("load", name):
            return self.catalog.load_table((NAMESPACE, name))

    def scan(
        self,
        commit: LakehouseCommit,
        name: str,
        where: BooleanExpression | None = None,
        fields: Sequence[str] = ("*",),
    ) -> DataScan:
        """A scan of one table exactly as `commit` recorded it, with its schema of the time."""

        if commit.expired_at is not None:
            raise ConflictError(
                f"lakehouse commit {commit.commit_id} was expired by snapshot retention"
            )
        state = commit.tables.get(name)
        if state is None:
            raise NotFoundError(f"Lakehouse table {name} in commit", commit.commit_id)
        table = self.table(name)
        if table.metadata.snapshot_by_id(state.snapshot_id) is None:
            raise ArtifactIntegrityError(
                f"lakehouse table {name} no longer has the snapshot of commit {commit.commit_id}"
            )
        return table.scan(
            row_filter=AlwaysTrue() if where is None else where,
            selected_fields=tuple(fields),
            snapshot_id=state.snapshot_id,
        )

    def read(
        self,
        commit: LakehouseCommit,
        name: str,
        where: BooleanExpression | None = None,
        fields: Sequence[str] = ("*",),
    ) -> pa.Table:
        """Rows of one table as of `commit`, in memory."""

        scan = self.scan(commit, name, where, fields)
        with table_operation("scan", name):
            return scan.to_arrow()

    def load(self, duck: Any, commit: LakehouseCommit, name: str, target: str) -> int:
        """Create the DuckDB table `target` from one table as of `commit`; returns its rows.

        Rows are streamed, so the table does not have to fit in memory. `target` is SQL and
        must not come from user input.
        """

        scan = self.scan(commit, name)
        failures: list[Exception] = []

        def batches(reader: pa.RecordBatchReader) -> Iterator[pa.RecordBatch]:
            try:
                yield from reader
            except Exception as error:
                failures.append(error)
                raise

        with table_operation("scan", name):
            reader = scan.to_arrow_batch_reader()
            duck.register(
                "_ragforge_rows", pa.RecordBatchReader.from_batches(reader.schema, batches(reader))
            )
            try:
                duck.execute(f"CREATE OR REPLACE TABLE {target} AS SELECT * FROM _ragforge_rows")
            except Exception:
                if failures:  # DuckDB replaced the storage error with one of its own.
                    raise failures[0] from None
                raise
            finally:
                duck.unregister("_ragforge_rows")
        return int(duck.execute(f"SELECT count(*) FROM {target}").fetchone()[0])

    def partitions(self, commit: LakehouseCommit, name: str) -> list[PartitionFiles]:
        """Live data files per partition of one table, oldest partition first."""

        definition = self.definitions[name]
        small = self.settings.lakehouse_target_file_bytes // 2
        scan = self.scan(commit, name)
        groups: dict[int | None, list[tuple[int, int]]] = {}
        with table_operation("plan", name):
            for task in scan.plan_files():
                value = _ordinal(task.file.partition[0]) if definition.partition else None
                groups.setdefault(value, []).append(
                    (task.file.record_count, task.file.file_size_in_bytes)
                )
        found = []
        for value in sorted(groups, key=lambda item: -1 if item is None else item):
            files = groups[value]
            label, where = _partition_filter(definition, value)
            found.append(
                PartitionFiles(
                    label=label,
                    where=where,
                    files=len(files),
                    rows=sum(rows for rows, _ in files),
                    bytes=sum(size for _, size in files),
                    small_files=sum(size < small for _, size in files),
                )
            )
        return found

    # Writing ----------------------------------------------------------------------------

    @contextmanager
    def exclusive(self) -> Iterator[Connection]:
        """Hold the writer lock, and yield the idle connection that holds it.

        Everything that changes a table or its files needs the lock, also what makes no
        commit: tags, snapshot expiry, and file deletion. Open a transaction on the connection
        for control-plane writes that must not survive a lost lock. Not reentrant.
        """

        with self.engine.connect() as connection:
            self._lock(connection)
            try:
                yield connection
            finally:
                self._unlock(connection)

    @contextmanager
    def write(self, operation: LakehouseOperation, run_id: UUID) -> Iterator["WriteSession"]:
        """Hold the writer lock and yield a session on tables at their recorded snapshots.

        Changes count once `WriteSession.commit` returns. Leaving the block without it, or
        with an error, sets every table back.
        """

        with self.exclusive() as connection:
            session = WriteSession(self, connection, operation, run_id)
            try:
                yield session
            finally:
                if not session.committed:
                    session.abandon()

    def _lock(self, connection: Connection) -> None:
        timeout = f"{self.settings.lakehouse_lock_timeout_seconds}s"
        with connection.begin():
            connection.execute(
                text("SELECT set_config('lock_timeout', :timeout, true)"), {"timeout": timeout}
            )
            # A session-level lock: it outlives this transaction, but not the connection.
            connection.execute(text(f"SELECT pg_advisory_lock({_LOCK_KEY})"))

    @staticmethod
    def _unlock(connection: Connection) -> None:
        try:
            if connection.in_transaction():
                connection.rollback()
            with connection.begin():
                connection.execute(text(f"SELECT pg_advisory_unlock({_LOCK_KEY})"))
        except Exception:
            # Closing the connection releases the lock; it must not return to the pool.
            connection.invalidate()


class WriteSession:
    """One lakehouse commit in progress. Get it from `Lakehouse.write`."""

    def __init__(
        self,
        lakehouse: Lakehouse,
        connection: Connection,
        operation: LakehouseOperation,
        run_id: UUID,
    ) -> None:
        self.lakehouse = lakehouse
        self.operation = operation
        self.run_id = run_id
        self.committed = False
        self._connection = connection
        with connection.begin():
            self.head = head_commit(connection)
            self.commit_id = int(
                connection.scalar(
                    text("SELECT nextval(pg_get_serial_sequence('lakehouse_commits', 'commit_id'))")
                )
                or 0
            )
        self.tables: dict[str, Table] = {}
        self.versions: dict[str, int] = {}
        """The schema version each table has now."""
        self.changed = False
        """Whether there is anything to commit."""
        self._added: dict[str, int] = {}
        self._digests: dict[str, str | None] = {}
        missing = [d for d in lakehouse.definitions.values() if not self._open(d)]
        if missing:
            self._create_all(missing)

    # Opening ----------------------------------------------------------------------------

    def _open(self, definition: TableDefinition) -> bool:
        """Load the table at its recorded snapshot. False when it does not exist yet."""

        name = definition.name
        recorded = self.head.tables.get(name) if self.head else None
        self._digests[name] = recorded.content_sha256 if recorded else None
        catalog = self.lakehouse.catalog
        with table_operation("load", name):
            exists = catalog.table_exists((NAMESPACE, name))
        if not exists:
            if recorded is not None:
                raise ArtifactIntegrityError(f"lakehouse table {name} is missing")
            return False
        table = self.lakehouse.table(name)
        self.tables[name] = table
        current = table.current_snapshot()
        if recorded is None:
            # Created by a writer that never committed, so no row in it counts yet.
            if current is not None and _total(current, "total-records"):
                self._set_back_to_empty(name)
            self.versions[name] = int(table.properties.get(VERSION_PROPERTY, "1"))
            steps = definition.evolutions[self.versions[name] - 1 :]
            for step in steps:
                self._apply(definition, step)
            if current is None or steps:
                self._empty_snapshot(name)
            self.changed = True
            return True
        if table.metadata.table_uuid != recorded.table_uuid:
            raise ArtifactIntegrityError(f"lakehouse table {name} was replaced by another table")
        self.versions[name] = recorded.schema_version
        if current is None or current.snapshot_id != recorded.snapshot_id:
            logger.warning(
                "lakehouse_unrecorded_snapshot",
                table=name,
                found=current.snapshot_id if current else None,
                recorded=recorded.snapshot_id,
            )
            self._set_back(name, recorded.snapshot_id)
        return True

    def _create_all(self, definitions: Sequence[TableDefinition]) -> None:
        """Create tables at the same time: each spends its time waiting for small uploads."""

        lakehouse = self.lakehouse
        ensure_bucket(lakehouse.objects, lakehouse.settings.lakehouse_bucket)
        lakehouse.catalog.create_namespace_if_not_exists(NAMESPACE)
        with ThreadPoolExecutor(max_workers=CREATE_WORKERS) as pool:
            # Each call runs in a copy of this context, which keeps its spans in this trace.
            calls = [
                pool.submit(copy_context().run, self._create, definition)
                for definition in definitions
            ]
        for call in calls:
            call.result()
        self.changed = True

    def _create(self, definition: TableDefinition) -> None:
        """Create a table at version 1 and evolve it to the current version."""

        name = definition.name
        lakehouse = self.lakehouse
        # A location of its own: maintenance deletes unknown files under it, and must never
        # find those of another database that uses the same bucket.
        location = f"s3://{lakehouse.settings.lakehouse_bucket}/{NAMESPACE}/{name}-{uuid4().hex}"
        with table_operation("create", name):
            self.tables[name] = lakehouse.catalog.create_table(
                (NAMESPACE, name),
                location=location,
                schema=definition.schema(),
                partition_spec=definition.partition_spec(),
                properties={
                    "format-version": "2",
                    "commit.retry.num-retries": "0",
                    "commit.manifest-merge.enabled": "true",
                    "write.metadata.delete-after-commit.enabled": "true",
                    "write.metadata.previous-versions-max": "20",
                    "write.target-file-size-bytes": str(
                        lakehouse.settings.lakehouse_target_file_bytes
                    ),
                    "comment": definition.description,
                    VERSION_PROPERTY: "1",
                },
            )
        self.versions[name] = 1
        for step in definition.evolutions:
            self._apply(definition, step)
        # Every commit names a snapshot of every table, so an empty table needs one too.
        self._empty_snapshot(name)

    def _empty_snapshot(self, name: str) -> None:
        table = self.tables[name]
        with table_operation("append", name):
            table.append(
                table.schema().as_arrow().empty_table(), snapshot_properties=self._properties()
            )

    def _set_back(self, name: str, snapshot_id: int) -> None:
        table = self.tables[name]
        if table.metadata.snapshot_by_id(snapshot_id) is None:
            raise ArtifactIntegrityError(
                f"lakehouse table {name} no longer has its recorded snapshot"
            )
        with table_operation("rollback", name):
            table.manage_snapshots().set_current_snapshot(snapshot_id=snapshot_id).commit()

    def _set_back_to_empty(self, name: str) -> None:
        """Undo appends that no commit ever recorded, back to the snapshot `_create` made."""

        snapshots = self.tables[name].metadata.snapshots
        first = min(snapshots, key=lambda snapshot: snapshot.sequence_number or 0)
        if _total(first, "total-records"):
            raise ArtifactIntegrityError(
                f"lakehouse table {name} has rows from its start, but no commit recorded it"
            )
        logger.warning("lakehouse_unrecorded_snapshot", table=name, recorded=None)
        self._set_back(name, first.snapshot_id)

    # Changing ---------------------------------------------------------------------------

    def outdated(self) -> dict[str, int]:
        """Tables whose schema version is behind this code's, with their version."""

        return {
            name: version
            for name, version in self.versions.items()
            if version < self.lakehouse.definitions[name].version
        }

    def append(self, name: str, rows: pa.Table) -> None:
        """Add rows to a history table. Appending no rows changes nothing."""

        if rows.num_rows == 0:
            return
        table, prepared = self._prepare(name, rows)
        before = _rows(table)
        with table_operation("append", name):
            table.append(prepared, snapshot_properties=self._properties())
        self._finish(name, before + rows.num_rows, rows.num_rows)

    def replace_all(self, name: str, rows: pa.Table, content_sha256: str) -> None:
        """Replace a state table's rows, unless it already holds rows with this digest."""

        if self._digests[name] == content_sha256:
            return
        table, prepared = self._prepare(name, rows)
        self._overwrite(table, name, prepared, AlwaysTrue())
        self._finish(name, rows.num_rows, rows.num_rows)
        self._digests[name] = content_sha256

    def replace_rows(self, name: str, rows: pa.Table, where: BooleanExpression) -> None:
        """Rewrite the rows that `where` selects. The table must keep its number of rows.

        `rows` keep their own `commit_id` and `record_version`.
        """

        table, prepared = self._prepare(name, rows)
        before = _rows(table)
        self._overwrite(table, name, prepared, where)
        self._finish(name, before, rows.num_rows)

    def evolve(self, name: str, step: Evolution) -> None:
        """Apply the next evolution step to a table. Repeating a step is harmless."""

        self._apply(self.lakehouse.definitions[name], step)
        # A snapshot has the schema of its time. This one shows the new columns.
        self._empty_snapshot(name)
        self.changed = True

    def _apply(self, definition: TableDefinition, step: Evolution) -> None:
        name = definition.name
        table = self.tables[name]
        version = self.versions[name] + 1
        existing = {field.name: field.field_type for field in table.schema().fields}
        with table_operation("evolve", name), table.transaction() as transaction:
            with transaction.update_schema() as update:
                for column in step.add:
                    if column.name not in existing:
                        update.add_column(column.name, column.type, doc=column.doc)
                for column_name, wider in step.widen.items():
                    if existing[column_name] != wider:
                        update.update_column(column_name, wider)
            transaction.set_properties({VERSION_PROPERTY: str(version)})
        self.versions[name] = version

    def _prepare(self, name: str, rows: pa.Table) -> tuple[Table, pa.Table]:
        """The table, and `rows` stamped, sorted, and cast to its live schema."""

        definition, table = self.lakehouse.definitions[name], self.tables[name]
        if (version := self.versions[name]) != definition.version:
            advice = (
                "run `ragforge lakehouse evolve`"
                if version < definition.version
                else "use the release that evolved it, or a later one"
            )
            raise ConflictError(
                f"lakehouse table {name} is at schema version {version} but this code writes "
                f"version {definition.version}; {advice}"
            )
        schema = table.schema().as_arrow()
        stamps = {COMMIT_COLUMN: self.commit_id, VERSION_COLUMN: version}
        for column, value in stamps.items():
            if column in schema.names and column not in rows.column_names:
                rows = rows.append_column(
                    column, pa.array([value] * rows.num_rows, schema.field(column).type)
                )
        if newer := set(schema.names) - set(rows.column_names):
            # A later release began to evolve the table and stopped before its commit.
            raise ConflictError(
                f"lakehouse table {name} has columns of a later schema version "
                f"({', '.join(sorted(newer))}); finish `ragforge lakehouse evolve` with the "
                "release that added them"
            )
        ordered = rows.sort_by([(column, "ascending") for column in definition.sort])
        return table, ordered.select(schema.names).cast(schema)

    def _overwrite(self, table: Table, name: str, rows: pa.Table, where: BooleanExpression) -> None:
        with table_operation("replace", name), warnings.catch_warnings():
            # Replacing the rows of an empty table is not a mistake here.
            warnings.filterwarnings("ignore", message="Delete operation did not match any records")
            table.overwrite(rows, overwrite_filter=where, snapshot_properties=self._properties())

    def _finish(self, name: str, expected: int, written: int) -> None:
        if (found := _rows(self.tables[name])) != expected:
            raise ArtifactIntegrityError(
                f"lakehouse table {name} has {found} rows after a write that should leave "
                f"{expected}"
            )
        self._added[name] = self._added.get(name, 0) + written
        self.changed = True

    def _properties(self) -> dict[str, str]:
        return {
            "ragforge.commit-id": str(self.commit_id),
            "ragforge.run-id": str(self.run_id),
            "ragforge.operation": self.operation,
        }

    # Ending -----------------------------------------------------------------------------

    def commit(
        self,
        *,
        complete: bool | None = None,
        source_time: datetime | None = None,
        record: Callable[[Connection, int], None] | None = None,
    ) -> LakehouseCommit:
        """Make every table's current snapshot official.

        `record` adds rows to the same transaction, such as the ledger of exported records.
        `complete` and `source_time` default to the previous commit's, which is right for an
        operation that reads nothing new from PostgreSQL.
        """

        states = [self._state(name) for name in self.lakehouse.definitions]
        if complete is None:
            complete = self.head.complete if self.head else False
        with self._connection.begin():
            if source_time is None and self.head is not None:
                source_time = self.head.source_time
            self._connection.execute(
                text(
                    "INSERT INTO lakehouse_commits (commit_id, run_id, operation, complete, "
                    "source_time) OVERRIDING SYSTEM VALUE VALUES (:id, :run, :operation, "
                    ":complete, COALESCE(:source_time, now()))"
                ),
                {
                    "id": self.commit_id,
                    "run": self.run_id,
                    "operation": self.operation,
                    "complete": complete,
                    "source_time": source_time,
                },
            )
            self._connection.execute(
                text(
                    "INSERT INTO lakehouse_commit_tables (commit_id, table_name, table_uuid, "
                    "snapshot_id, schema_version, row_count, file_count, total_bytes, added_rows, "
                    "content_sha256) VALUES (:commit, :table, :table_uuid, :snapshot_id, "
                    ":schema_version, :row_count, :file_count, :total_bytes, :added_rows, "
                    ":content_sha256)"
                ),
                [{"commit": self.commit_id, **state.model_dump()} for state in states],
            )
            if record is not None:
                record(self._connection, self.commit_id)
            [committed] = _commits(
                self._connection, "WHERE commit_id = :id", {"id": self.commit_id}
            )
        self.committed = True
        logger.info(
            "lakehouse_committed",
            commit_id=self.commit_id,
            operation=self.operation,
            complete=complete,
            added_rows=sum(self._added.values()),
        )
        return committed

    def _state(self, name: str) -> LakehouseTableState:
        table = self.tables[name]
        snapshot = table.current_snapshot()
        assert snapshot is not None
        return LakehouseTableState(
            table=name,
            table_uuid=table.metadata.table_uuid,
            snapshot_id=snapshot.snapshot_id,
            schema_version=self.versions[name],
            row_count=_total(snapshot, "total-records"),
            file_count=_total(snapshot, "total-data-files"),
            total_bytes=_total(snapshot, "total-files-size"),
            added_rows=self._added.get(name, 0),
            content_sha256=self._digests[name],
        )

    def abandon(self) -> None:
        """Set changed tables back now. If that fails, the next writer does it."""

        if self.head is None:
            return
        for name, recorded in self.head.tables.items():
            table = self.tables.get(name)
            current = table.current_snapshot() if table else None
            if current is None or current.snapshot_id == recorded.snapshot_id:
                continue
            try:
                self._set_back(name, recorded.snapshot_id)
            except Exception as error:
                logger.warning(
                    "lakehouse_set_back_deferred", table=name, error_type=type(error).__name__
                )


def head_commit(connection: Connection) -> LakehouseCommit | None:
    found = _commits(connection, "ORDER BY commit_id DESC LIMIT 1", {})
    return found[0] if found else None


def _commits(
    connection: Connection, clause: str, parameters: Mapping[str, Any]
) -> list[LakehouseCommit]:
    commits = connection.execute(
        text(f"SELECT {_COMMIT_COLUMNS} FROM lakehouse_commits {clause}"), dict(parameters)
    ).mappings()
    found = [dict(row) for row in commits]
    tables: dict[int, dict[str, LakehouseTableState]] = {row["commit_id"]: {} for row in found}
    for row in connection.execute(
        text(
            "SELECT commit_id, table_name, table_uuid, snapshot_id, schema_version, row_count, "
            "file_count, total_bytes, added_rows, content_sha256 FROM lakehouse_commit_tables "
            "WHERE commit_id = ANY(:ids)"
        ),
        {"ids": list(tables)},
    ).mappings():
        values = dict(row)
        name = values.pop("table_name")
        tables[values.pop("commit_id")][name] = LakehouseTableState(table=name, **values)
    return [LakehouseCommit(**row, tables=tables[row["commit_id"]]) for row in found]


def _total(snapshot: Snapshot, name: str) -> int:
    value = snapshot.summary.additional_properties.get(name) if snapshot.summary else None
    return int(value or 0)


def _rows(table: Table) -> int:
    snapshot = table.current_snapshot()
    return _total(snapshot, "total-records") if snapshot else 0


def _ordinal(value: Any) -> int:
    """Months or days since 1970, however PyIceberg represents the partition value."""

    return (value - date(1970, 1, 1)).days if isinstance(value, date) else int(value)


def _partition_filter(
    definition: TableDefinition, value: int | None
) -> tuple[str, BooleanExpression]:
    if definition.partition is None or value is None:
        return "all", AlwaysTrue()
    column, transform = definition.partition
    if str(transform) == "month":
        start = datetime(1970 + value // 12, value % 12 + 1, 1, tzinfo=UTC)
        following = value + 1
        end = datetime(1970 + following // 12, following % 12 + 1, 1, tzinfo=UTC)
        label = f"{start:%Y-%m}"
    else:
        start = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=value)
        end = start + timedelta(days=1)
        label = f"{start:%Y-%m-%d}"
    where = parse(f"{column} >= '{start.isoformat()}' and {column} < '{end.isoformat()}'")
    return label, where
