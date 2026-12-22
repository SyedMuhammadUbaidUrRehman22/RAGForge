"""Schema evolution and backfill of the lakehouse tables, without a reset.

`evolve` changes metadata only. It applies the evolutions that this code's table definitions
have and the tables lack, then makes one lakehouse commit. No data file is rewritten, the
tables keep their identity, and every earlier commit reads as before. Rows written before keep
their `record_version`, and their new columns read as null.

`backfill` fills those columns, one partition at a time: the rows behind the table's version get
the columns that the later evolutions derive, and the partition is rewritten. Each partition is
its own lakehouse commit, so a stopped backfill keeps its progress and resumes where it
stopped. Only history tables need it: a sync rewrites a state table whose version changed.
"""

import time
from collections.abc import Callable, Iterator, Sequence
from itertools import islice
from typing import Literal
from uuid import UUID

import pyarrow as pa
import pyarrow.compute as pc
from pydantic import BaseModel
from pyiceberg.expressions import AlwaysTrue, And, BooleanExpression
from pyiceberg.expressions.parser import parse

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ConflictError
from ragforge.lakehouse.store import Lakehouse, PartitionFiles
from ragforge.lakehouse.tables import VERSION_COLUMN, TableDefinition
from ragforge.processing.stage import AttemptFunction, Outcome, StageRun, run_stage, succeed
from ragforge.storage.runs import RunSubject

EVOLUTION_STAGE = "lakehouse_evolution"
BACKFILL_STAGE = "lakehouse_backfill"


class TableEvolution(BaseModel):
    table: str
    from_version: int
    to_version: int


class EvolutionReport(BaseModel):
    run_id: UUID
    outcome: Literal["created", "unchanged"]
    commit_id: int | None
    tables: list[TableEvolution]


class BackfilledPartition(BaseModel):
    table: str
    partition: str
    """The partition's label, such as `2026-12`, or `all` for an unpartitioned table."""
    rows: int
    """Rows brought to the current version."""
    commit_id: int


class BackfillReport(BaseModel):
    run_id: UUID
    outcome: Literal["created", "unchanged"]
    partitions: list[BackfilledPartition]
    remaining: dict[str, int]
    """Rows still behind their table's version, per table that has any."""


class LakehouseEvolution:
    def __init__(self, lakehouse: Lakehouse, sleep: Callable[[float], None] = time.sleep) -> None:
        self.lakehouse = lakehouse
        self.sleep = sleep

    def evolve(self, correlation_id: UUID | None = None) -> EvolutionReport:
        """Bring every table that is behind its definition up to it, in one commit.

        Running it again repairs a run that stopped between the Iceberg schema change and the
        commit: PostgreSQL still records the old version, and repeating a step is harmless.
        """

        evolved: list[TableEvolution] = []
        commit_id: int | None = None

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            nonlocal commit_id
            # Without a commit there are no tables, and opening a session would create them.
            if self.lakehouse.head() is not None:
                with self.lakehouse.write("evolve", run) as session:
                    found = []
                    for name, version in session.outdated().items():
                        definition = self.lakehouse.definitions[name]
                        for step in definition.evolutions[version - 1 :]:
                            session.evolve(name, step)
                        found.append(
                            TableEvolution(
                                table=name, from_version=version, to_version=definition.version
                            )
                        )
                    if session.changed:
                        commit_id = session.commit().commit_id
                        evolved.extend(found)
            return self._succeed(run, attempt_id, started, commit_id is not None, 0)

        run = self._run(EVOLUTION_STAGE, attempt, correlation_id)
        return EvolutionReport(
            run_id=run.run_id,
            outcome="unchanged" if commit_id is None else "created",
            commit_id=commit_id,
            tables=evolved,
        )

    def outdated_rows(self) -> dict[str, int]:
        """Rows behind their table's schema version in the latest commit, per table with any."""

        head = self.lakehouse.head()
        if head is None:
            return {}
        counts = {
            name: self._outdated(head, name, AlwaysTrue()) for name in self._history_tables(None)
        }
        return {name: count for name, count in counts.items() if count}

    def backfill(
        self,
        tables: Sequence[str] | None = None,
        max_partitions: int | None = None,
        correlation_id: UUID | None = None,
    ) -> BackfillReport:
        """Fill the columns that rows written before an evolution lack.

        Every history table is backfilled unless `tables` names some, partition by partition,
        oldest first, and at most `max_partitions` of them. A partition is rewritten in memory,
        so it must fit there; an unpartitioned table is one partition.
        """

        selected = self._history_tables(tables)
        if max_partitions is not None and max_partitions < 1:
            raise ValueError("max_partitions must be at least 1")
        filled: list[BackfilledPartition] = []
        remaining: dict[str, int] = {}

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            nonlocal remaining
            rewritten_bytes = 0
            head = self.lakehouse.head()
            if head is not None:
                self._require_evolved(head, selected)
                # A retry keeps what earlier attempts committed, and it counts to the limit.
                limit = None if max_partitions is None else max_partitions - len(filled)
                for name, partition in islice(self._outdated_partitions(head, selected), limit):
                    if done := self._backfill_partition(run, name, partition):
                        filled.append(done)
                        rewritten_bytes += partition.bytes
            remaining = self.outdated_rows()
            return self._succeed(run, attempt_id, started, bool(filled), rewritten_bytes)

        run = self._run(BACKFILL_STAGE, attempt, correlation_id)
        return BackfillReport(
            run_id=run.run_id,
            outcome="created" if filled else "unchanged",
            partitions=filled,
            remaining=remaining,
        )

    def _history_tables(self, names: Sequence[str] | None) -> list[str]:
        history = [d.name for d in self.lakehouse.definitions.values() if d.kind == "history"]
        if names is None:
            return history
        if others := sorted(set(names) - set(history)):
            raise ValueError(
                f"cannot backfill {', '.join(others)}: only history tables are backfilled "
                f"({', '.join(history)})"
            )
        return [name for name in history if name in names]

    def _require_evolved(self, head: LakehouseCommit, names: Sequence[str]) -> None:
        for name in names:
            state, version = head.tables.get(name), self.lakehouse.definitions[name].version
            if state is not None and state.schema_version != version:
                raise ConflictError(
                    f"lakehouse table {name} is at schema version {state.schema_version} but this "
                    f"code writes version {version}; run `ragforge lakehouse evolve`"
                )

    def _outdated(self, commit: LakehouseCommit, name: str, where: BooleanExpression) -> int:
        """Rows that `where` selects and that are behind the table's version in `commit`."""

        state = commit.tables.get(name)
        if state is None or state.schema_version == 1:
            return 0
        behind = And(where, parse(f"{VERSION_COLUMN} < {state.schema_version}"))
        return int(self.lakehouse.read(commit, name, behind, (VERSION_COLUMN,)).num_rows)

    def _outdated_partitions(
        self, commit: LakehouseCommit, names: Sequence[str]
    ) -> Iterator[tuple[str, PartitionFiles]]:
        for name in names:
            if name not in commit.tables:
                continue
            for partition in self.lakehouse.partitions(commit, name):
                if self._outdated(commit, name, partition.where):
                    yield name, partition

    def _backfill_partition(
        self, run: UUID, name: str, partition: PartitionFiles
    ) -> BackfilledPartition | None:
        definition = self.lakehouse.definitions[name]
        with self.lakehouse.write("backfill", run) as session:
            assert session.head is not None
            rows = self.lakehouse.read(session.head, name, partition.where)
            behind = pc.sum(pc.less(rows.column(VERSION_COLUMN), definition.version)).as_py()
            if not behind:  # another backfill got here first
                return None
            session.replace_rows(name, _upgraded(definition, rows), partition.where)
            commit = session.commit()
        return BackfilledPartition(
            table=name, partition=partition.label, rows=behind, commit_id=commit.commit_id
        )

    def _run(self, stage: str, attempt: AttemptFunction, correlation_id: UUID | None) -> StageRun:
        settings = self.lakehouse.settings
        return run_stage(
            self.lakehouse.engine,
            stage,
            attempt,
            max_attempts=settings.lakehouse_max_attempts,
            backoff_seconds=settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("corpus", "lakehouse"),
            context={},
        )

    def _succeed(
        self, run: UUID, attempt_id: UUID, started: float, changed: bool, byte_count: int
    ) -> Outcome:
        outcome: Outcome = "created" if changed else "unchanged"
        with self.lakehouse.engine.begin() as connection:
            succeed(connection, run, attempt_id, started, outcome, byte_count)
        return outcome


def _upgraded(definition: TableDefinition, rows: pa.Table) -> pa.Table:
    """`rows` at the current version, with what later evolutions derive for each of them.

    Rows are grouped by the version they were written with, so a column that a row already has
    is never derived again. An evolution without `derive` leaves its columns null.
    """

    written = rows.column(VERSION_COLUMN)
    groups = []
    for version in written.unique().to_pylist():
        group = rows.filter(pc.equal(written, version))
        for step in definition.evolutions[version - 1 :]:
            if step.derive is not None:
                for name, values in step.derive(group).items():
                    group = _with_column(group, name, values)
        stamps = pa.array([definition.version] * group.num_rows)
        groups.append(_with_column(group, VERSION_COLUMN, stamps))
    return pa.concat_tables(groups)


def _with_column(rows: pa.Table, name: str, values: pa.Array) -> pa.Table:
    """`rows` with one column replaced, cast to the type the table has for it now."""

    index = rows.schema.get_field_index(name)
    column = rows.schema.field(index)
    return rows.set_column(index, column, values.cast(column.type))
