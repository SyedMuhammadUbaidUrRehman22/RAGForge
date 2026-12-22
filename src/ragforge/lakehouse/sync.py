"""Exports PostgreSQL and the Silver artifacts to the Iceberg tables, one batch at a time.

A sync is one `lakehouse_sync` run. For each batch it takes the writer lock, reads both state
tables and the oldest records the export ledger does not have from one PostgreSQL snapshot,
closes that transaction, writes to Iceberg, and commits the ledger rows with the snapshots.

- The snapshot is opened after the lock is held, so it sees the ledger of every earlier commit.
  A batch that fails or is killed leaves no ledger rows, and is exported again from the last
  commit. Retries therefore never repeat a committed batch.
- A Silver artifact that is missing or damaged is left out alone. Everything else is exported,
  and the run then fails, so that an operator sees it.
- A sync never evolves a table. `ragforge lakehouse evolve` does.
"""

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from typing import Literal
from uuid import UUID

import pyarrow as pa
import structlog
from pydantic import BaseModel
from sqlalchemy import Connection

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError
from ragforge.lakehouse import extract
from ragforge.lakehouse.ledger import SOURCES, pending_entities, record_exports
from ragforge.lakehouse.store import Lakehouse
from ragforge.processing.stage import Outcome, run_stage, succeed
from ragforge.storage.objects import read_verified
from ragforge.storage.runs import RunSubject

STAGE = "lakehouse_sync"
_STATE = {"documents": extract.documents, "corpus_sets": extract.corpus_sets}
# `normalized_documents` is read separately, because it also reads artifacts.
_HISTORY = {
    "chunks": extract.chunks,
    "embeddings": extract.embeddings,
    "pipeline_facts": extract.pipeline_facts,
    "evaluation_results": extract.evaluation_results,
}
logger = structlog.get_logger()


class SyncReport(BaseModel):
    """What one sync call committed, over all of its attempts."""

    run_id: UUID
    correlation_id: UUID
    outcome: Literal["created", "unchanged"]
    commits: list[int]
    """The lakehouse commits this run made, in order."""
    exported: dict[str, int]
    """Records exported to each history table."""
    rows: dict[str, int]
    """Rows written to each table."""
    complete: bool
    """The lakehouse had everything PostgreSQL had when it was last read."""


@dataclass
class _Progress:
    """What the call has made durable so far, and what it could not read."""

    exported: dict[str, int]
    rows: dict[str, int]
    commits: list[int] = field(default_factory=list)
    grown_bytes: int = 0
    complete: bool = False
    damaged: dict[UUID, None] = field(default_factory=dict)
    """Normalizations with an unreadable artifact, in the order found."""

    def add(
        self,
        commit: LakehouseCommit,
        previous: LakehouseCommit | None,
        exported: Mapping[str, Sequence[UUID]],
    ) -> None:
        self.commits.append(commit.commit_id)
        for name, entities in exported.items():
            self.exported[name] += len(entities)
        for name, state in commit.tables.items():
            self.rows[name] += state.added_rows
        self.grown_bytes += _size(commit) - _size(previous)


@dataclass(frozen=True)
class _Batch:
    """Everything one commit writes, read at `moment`."""

    moment: datetime
    state: dict[str, pa.Table]
    history: dict[str, pa.Table]
    exported: dict[str, list[UUID]]
    more: bool
    """Records are left for another batch."""


class LakehouseSync:
    def __init__(self, lakehouse: Lakehouse, sleep: Callable[[float], None] = time.sleep) -> None:
        self.lakehouse = lakehouse
        self.sleep = sleep

    def sync(self, correlation_id: UUID | None = None) -> SyncReport:
        """Export what PostgreSQL has and the lakehouse lacks, until nothing is left.

        Raises `ConflictError` when a table has to be evolved first, and
        `ArtifactIntegrityError`, after exporting everything else, when a Silver artifact
        cannot be read.
        """

        settings = self.lakehouse.settings
        progress = _Progress(
            exported={source.table: 0 for source in SOURCES},
            rows={name: 0 for name in self.lakehouse.definitions},
        )

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            grown_before = progress.grown_bytes
            while self._export_batch(run, progress):
                pass
            if progress.damaged:
                raise ArtifactIntegrityError(
                    f"{len(progress.damaged)} Silver artifact(s) are missing or damaged, first "
                    f"of normalization {next(iter(progress.damaged))}; everything else was "
                    "exported. Run `ragforge reconcile --repair`, then sync again"
                )
            outcome: Outcome = "created" if progress.commits else "unchanged"
            with self.lakehouse.engine.begin() as connection:
                grown = max(0, progress.grown_bytes - grown_before)
                succeed(connection, run, attempt_id, started, outcome, grown)
            return outcome

        execution = run_stage(
            self.lakehouse.engine,
            STAGE,
            attempt,
            max_attempts=settings.lakehouse_max_attempts,
            backoff_seconds=settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("corpus", "lakehouse"),
            context={},
        )
        return SyncReport(
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome="created" if progress.commits else "unchanged",
            commits=progress.commits,
            exported=progress.exported,
            rows=progress.rows,
            complete=progress.complete,
        )

    def _export_batch(self, run: UUID, progress: _Progress) -> bool:
        """Export one batch in at most one commit. True when records are left."""

        with self.lakehouse.write("sync", run) as session:
            if outdated := session.outdated():
                behind = ", ".join(
                    f"{name} (version {version})" for name, version in sorted(outdated.items())
                )
                raise ConflictError(
                    f"lakehouse tables are behind this code's schema: {behind}; "
                    "run `ragforge lakehouse evolve`, then sync again"
                )
            batch = self._read_batch(progress.damaged)
            for name, rows in batch.state.items():
                digest = extract.content_digest(self.lakehouse.definitions[name], rows)
                session.replace_all(name, rows, digest)
            for name, rows in batch.history.items():
                session.append(name, rows)
            progress.complete = not batch.more and not progress.damaged
            completes = progress.complete and session.head is not None and not session.head.complete
            # A record without rows still has to reach the ledger, or it stays pending.
            needed = session.changed or completes or any(batch.exported.values())
            if needed:
                committed = session.commit(
                    complete=progress.complete,
                    source_time=batch.moment,
                    record=partial(_record, batch.exported),
                )
                progress.add(committed, session.head, batch.exported)
        logger.info(
            "lakehouse_sync_batch",
            exported={name: len(entities) for name, entities in batch.exported.items()},
            state_rows={name: rows.num_rows for name, rows in batch.state.items()},
            damaged=len(progress.damaged),
            committed=needed,
            more=batch.more,
        )
        return batch.more

    def _read_batch(self, damaged: dict[UUID, None]) -> _Batch:
        """The next batch, from one PostgreSQL snapshot that is closed on return."""

        limit = self.lakehouse.settings.lakehouse_batch_entities
        history: dict[str, pa.Table] = {}
        exported: dict[str, list[UUID]] = {}
        more = False
        with extract.snapshot(self.lakehouse.engine) as (connection, moment):
            state = {name: read(connection) for name, read in _STATE.items()}
            for source in SOURCES:
                name = source.table
                artifacts = name == "normalized_documents"
                found = pending_entities(
                    connection, name, limit + 1, list(damaged) if artifacts else []
                )
                more = more or len(found) > limit
                entities = found[:limit]
                if artifacts:
                    history[name], entities = self._read_documents(connection, entities, damaged)
                else:
                    history[name] = _HISTORY[name](connection, entities)
                exported[name] = entities
        return _Batch(moment, state, history, exported, more)

    def _read_documents(
        self, connection: Connection, normalizations: list[UUID], damaged: dict[UUID, None]
    ) -> tuple[pa.Table, list[UUID]]:
        """Rows and IDs of the readable artifacts; the others are added to `damaged`.

        One record per call, so that a damaged artifact leaves out only itself.
        """

        def read(uri: str, sha256: str, size: int) -> bytes:
            return read_verified(self.lakehouse.objects, uri, sha256, size)

        parts = [extract.normalized_documents(connection, [], read)]
        readable = []
        for normalization in normalizations:
            try:
                parts.append(extract.normalized_documents(connection, [normalization], read))
            except ArtifactIntegrityError:
                damaged[normalization] = None
            else:
                readable.append(normalization)
        return pa.concat_tables(parts).combine_chunks(), readable


def _record(exported: Mapping[str, Sequence[UUID]], connection: Connection, commit_id: int) -> None:
    for table, entities in exported.items():
        record_exports(connection, table, entities, commit_id)


def _size(commit: LakehouseCommit | None) -> int:
    """Bytes of the data files a commit's tables hold."""

    return sum(state.total_bytes for state in commit.tables.values()) if commit else 0
