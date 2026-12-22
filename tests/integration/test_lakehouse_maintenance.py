"""Compaction, snapshot retention, and file removal keep every row that anything can still ask for.

Readability is proven by reading: every table of every commit that survives, after the files
were deleted.
"""

import io
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pyarrow as pa
import pytest
from sqlalchemy import text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from conftest import record_run
from lakehouse_support import build_document, export_all

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse import extract
from ragforge.lakehouse import maintenance as module
from ragforge.lakehouse.maintenance import LakehouseMaintenance, MaintenanceReport
from ragforge.lakehouse.store import Lakehouse, WriteSession
from ragforge.lakehouse.tables import TABLES, Column, Evolution, TableDefinition

pytestmark = pytest.mark.integration

DAY = 86400


def configured(
    lakehouse: Lakehouse, definitions: tuple[TableDefinition, ...] = TABLES, **settings: Any
) -> Lakehouse:
    """The same lakehouse with other settings."""

    update = {f"lakehouse_{name}": value for name, value in settings.items()}
    return Lakehouse(
        lakehouse.engine,
        lakehouse.objects,
        lakehouse.settings.model_copy(update=update),
        definitions,
    )


def maintain(lakehouse: Lakehouse, **arguments: Any) -> MaintenanceReport:
    return LakehouseMaintenance(lakehouse, sleep=lambda _: None).maintain(**arguments)


def publish(
    lakehouse: Lakehouse, ingestion: IngestionService, tmp_path: Path, name: str
) -> LakehouseCommit:
    build_document(ingestion, tmp_path / f"{name}.md", f"# {name}\n\nAbout {name}.", lexical=False)
    return export_all(lakehouse)


def advance(lakehouse: Lakehouse) -> LakehouseCommit:
    """A complete commit that changes no table, which costs far less than an export."""

    with lakehouse.write("sync", record_run(lakehouse.engine)) as session:
        return session.commit(complete=True)


def listing(lakehouse: Lakehouse) -> dict[str, int]:
    objects = lakehouse.objects.list_objects(lakehouse.settings.lakehouse_bucket, recursive=True)
    return {str(item.object_name): item.size or 0 for item in objects}


def location(lakehouse: Lakehouse, table: str) -> str:
    """The key prefix of a table's files, without a trailing slash."""

    prefix = f"s3://{lakehouse.settings.lakehouse_bucket}/"
    return lakehouse.table(table).location().removeprefix(prefix)


def reset_control_plane(lakehouse: Lakehouse) -> None:
    """Forget every table and commit, as a new database on the same bucket would."""

    with lakehouse.engine.begin() as connection:
        for table in (
            "lakehouse_exports",
            "lakehouse_commit_tables",
            "lakehouse_commits",
            "iceberg_tables",
        ):
            connection.execute(text(f"DELETE FROM {table}"))


def put(lakehouse: Lakehouse, key: str) -> None:
    bucket = lakehouse.settings.lakehouse_bucket
    lakehouse.objects.put_object(bucket, key, io.BytesIO(b"stray"), 5)


def contents(lakehouse: Lakehouse, commit: LakehouseCommit) -> dict[str, str]:
    """A digest of every row of every table, read from storage."""

    current = lakehouse.commit(commit.commit_id)
    return {
        name: extract.content_digest(definition, lakehouse.read(current, name))
        for name, definition in lakehouse.definitions.items()
    }


def files(lakehouse: Lakehouse, commit: LakehouseCommit, table: str, **where: Any) -> set[str]:
    """Keys of the data files of a table in a commit."""

    prefix = f"s3://{lakehouse.settings.lakehouse_bucket}/"
    tasks = lakehouse.scan(commit, table, **where).plan_files()
    return {task.file.file_path.removeprefix(prefix) for task in tasks}


def unexpired(lakehouse: Lakehouse) -> list[int]:
    return sorted(c.commit_id for c in lakehouse.commits() if c.expired_at is None)


def snapshot_ids(lakehouse: Lakehouse, table: str) -> set[int]:
    return {s.snapshot_id for s in lakehouse.table(table).metadata.snapshots}


def control_plane(lakehouse: Lakehouse) -> list[Any]:
    """Everything in PostgreSQL that maintenance could write."""

    with lakehouse.engine.connect() as connection:
        return [
            connection.execute(text(f"SELECT * FROM {table} ORDER BY 1, 2")).all()
            for table in (
                "pipeline_runs",
                "stage_attempts",
                "lakehouse_commits",
                "lakehouse_commit_tables",
                "iceberg_tables",
            )
        ]


def add_evaluation(lakehouse: Lakehouse) -> UUID:
    evaluation = uuid4()
    with lakehouse.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO retrieval_configurations (fingerprint, method, configuration) "
                "VALUES (repeat('a', 64), 'bm25', '{}') ON CONFLICT DO NOTHING"
            )
        )
        connection.execute(
            text(
                "INSERT INTO evaluation_runs (evaluation_run_id, dataset, dataset_sha256, "
                "fingerprint, corpus_sha256, k, query_count, metrics, results) VALUES (:id, 'd', "
                "repeat('b', 64), repeat('a', 64), repeat('c', 64), 5, 1, '{}', '[]')"
            ),
            {"id": evaluation},
        )
    return evaluation


def tag(lakehouse: Lakehouse, commit: LakehouseCommit, name: str) -> None:
    with lakehouse.exclusive():
        for table, state in commit.tables.items():
            lakehouse.table(table).manage_snapshots().create_tag(state.snapshot_id, name).commit()


def pin(lakehouse: Lakehouse, commit: LakehouseCommit) -> UUID:
    """What pinning an evaluation leaves behind: tags, and the row that backs them."""

    evaluation = add_evaluation(lakehouse)
    tag(lakehouse, commit, f"evaluation-{evaluation}")
    with lakehouse.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO lakehouse_evaluation_pins (evaluation_run_id, status, commit_id, "
                "corpus_sha256, chunking_fingerprint, analyzer, chunk_set_count, chunk_count) "
                "VALUES (:id, 'pinned', :commit, repeat('c', 64), repeat('d', 64), 'a', 1, 1)"
            ),
            {"id": evaluation, "commit": commit.commit_id},
        )
    return evaluation


def test_compaction_merges_small_files_without_changing_a_row(
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = configured(lakehouse, compaction_min_files=2)
    build_document(ingestion, tmp_path / "old.md", "# Old\n\nFrom January.", lexical=False)
    with subject.engine.begin() as connection:
        connection.execute(text("UPDATE chunk_sets SET created_at = '2026-01-15T00:00:00Z'"))
    export_all(subject)
    for name in ("one", "two"):
        before = publish(subject, ingestion, tmp_path, name)
    rows = contents(subject, before)
    january, later = subject.partitions(before, "chunks")
    assert (january.files, later.files) == (1, 2)
    untouched = files(subject, before, "chunks", where=january.where)

    # A rewrite that changed a value would become the only copy once the old snapshots expire.
    original = WriteSession.replace_rows

    def corrupt(session: WriteSession, name: str, found: pa.Table, where: Any) -> None:
        column = found.schema.get_field_index("record_version")
        changed = pa.array([9] * found.num_rows, found.schema.field(column).type)
        original(
            session, name, found.set_column(column, found.schema.field(column), changed), where
        )

    monkeypatch.setattr(WriteSession, "replace_rows", corrupt)
    with pytest.raises(ArtifactIntegrityError, match="compaction changed the rows"):
        maintain(subject)
    monkeypatch.undo()
    assert subject.head() == before
    assert contents(subject, before) == rows

    # A table that is behind the code's schema version cannot be written, so it is left alone.
    newer = tuple(
        TableDefinition(
            d.name,
            d.kind,
            d.description,
            d.key,
            d.columns,
            d.sort,
            d.partition,
            (Evolution(reason="test", add=(Column("extra", d.columns[0].type, "x", False),)),),
        )
        if d.name == "chunks"
        else d
        for d in TABLES
    )
    skipped = maintain(configured(subject, newer), dry_run=True)
    assert "chunks" not in {entry.table for entry in skipped.compacted}
    assert skipped.compacted

    report = maintain(subject)
    assert report.outcome == "created"
    compacted = {(e.table, e.partition): (e.files_before, e.files_after) for e in report.compacted}
    month = later.label
    assert compacted[("chunks", month)] == (2, 1)
    assert ("chunks", january.label) not in compacted
    assert {table for table, _ in compacted} == {"chunks", "normalized_documents", "pipeline_facts"}
    head = subject.head()
    assert head is not None and head.commit_id > before.commit_id
    assert (head.complete, head.source_time) == (before.complete, before.source_time)
    # One commit per table.
    assert [c.operation for c in subject.commits(3)] == ["compact"] * 3
    assert head.commit_id - before.commit_id >= 3
    assert [part.files for part in subject.partitions(head, "chunks")] == [1, 1]
    assert files(subject, head, "chunks", where=january.where) == untouched
    # The digests cover commit_id and record_version, and the old commit is still readable.
    assert contents(subject, head) == rows
    assert contents(subject, before) == rows
    # Commits are within the retention and files within the grace period.
    assert (report.expired_commits, report.deleted_files) == ([], 0)
    # The empty snapshot of the table's creation, and the first half of the overwrite.
    assert report.expired_snapshots["chunks"] == 2

    again = maintain(subject)
    assert (again.outcome, again.compacted, again.expired_snapshots) == ("unchanged", [], {})
    assert subject.head() == head
    with subject.engine.connect() as connection:
        runs = connection.execute(
            text(
                "SELECT status FROM pipeline_runs WHERE stage = 'lakehouse_maintenance' "
                "ORDER BY started_at"
            )
        ).all()
    assert [run.status for run in runs] == ["failed", "succeeded", "succeeded"]


def test_retention_keeps_what_pins_and_unpinned_exports_need_and_nothing_else(
    lakehouse: Lakehouse, ingestion: IngestionService, tmp_path: Path
) -> None:
    subject = configured(
        lakehouse, retention_seconds=0, orphan_grace_seconds=0, compaction_min_files=100
    )
    c1 = publish(subject, ingestion, tmp_path, "a")
    c2 = publish(subject, ingestion, tmp_path, "b")
    released = pin(subject, c2)
    c3 = publish(subject, ingestion, tmp_path, "c")  # exports the pinned evaluation
    c4 = advance(subject)
    add_evaluation(subject)  # measured, not pinned yet
    c5 = export_all(subject)  # exports it
    c6 = advance(subject)
    c7 = advance(subject)
    tag(subject, c1, f"evaluation-{uuid4()}")  # left by a pin that never got its row
    with subject.exclusive():
        documents = subject.table("documents")
        documents.manage_snapshots().create_tag(
            c3.tables["documents"].snapshot_id, "by-hand"
        ).commit()

    kept = [c2, c4, c5, c6, c7]
    rows = {c.commit_id: contents(subject, c) for c in kept}
    gone = files(subject, c1, "documents")

    report = maintain(subject)
    assert report.expired_commits == [c1.commit_id, c3.commit_id]
    assert unexpired(subject) == [c.commit_id for c in kept]
    assert report.deleted_files > 0 and report.deleted_bytes > 0
    assert not gone & listing(subject).keys()
    for commit in kept:
        assert contents(subject, commit) == rows[commit.commit_id]
    with pytest.raises(ConflictError, match="expired"):
        subject.read(subject.commit(c1.commit_id), "documents")
    head = subject.head()
    assert head is not None and subject.commit_as_of(head.source_time) == head
    documents = subject.table("documents")
    assert set(documents.refs()) == {"main", "by-hand", f"evaluation-{released}"}
    # The tag placed by hand keeps its snapshot although its commit expired.
    assert c3.tables["documents"].snapshot_id in snapshot_ids(subject, "documents")
    assert c1.tables["documents"].snapshot_id not in snapshot_ids(subject, "documents")
    assert maintain(subject).outcome == "unchanged"

    pinned_files = files(subject, subject.commit(c2.commit_id), "documents")
    with subject.engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE lakehouse_evaluation_pins SET status = 'released' "
                "WHERE evaluation_run_id = :id"
            ),
            {"id": released},
        )
    report = maintain(subject)
    assert report.expired_commits == [c2.commit_id]
    assert set(subject.table("chunks").refs()) == {"main"}
    assert not pinned_files & listing(subject).keys()
    for commit in (c4, c5, c6, c7):
        assert contents(subject, commit) == rows[commit.commit_id]


def test_an_interrupted_run_is_finished_and_damage_stops_every_deletion(
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subject = configured(
        lakehouse, retention_seconds=4 * DAY, orphan_grace_seconds=0, compaction_min_files=100
    )
    c1 = publish(subject, ingestion, tmp_path, "a")
    c2 = publish(subject, ingestion, tmp_path, "b")
    c3 = publish(subject, ingestion, tmp_path, "c")
    with subject.engine.begin() as connection:
        for commit, days in ((c1, 10), (c2, 5)):
            connection.execute(
                text(
                    "UPDATE lakehouse_commits SET source_time = source_time - :age, "
                    "created_at = created_at - :age WHERE commit_id = :id"
                ),
                {"age": timedelta(days=days), "id": commit.commit_id},
            )
    cutoff = c3.source_time - timedelta(days=4)
    rows = {c.commit_id: contents(subject, c) for c in (c2, c3)}
    gone = files(subject, c1, "documents")
    old_snapshot = c1.tables["documents"].snapshot_id

    def crash(*_: Any) -> None:
        raise RuntimeError("killed")

    # Killed after PostgreSQL expired the commit, before Iceberg heard of it.
    monkeypatch.setattr(module, "_table_expiry", crash)
    with pytest.raises(RuntimeError):
        maintain(subject)
    monkeypatch.undo()
    assert unexpired(subject) == [c2.commit_id, c3.commit_id]
    assert old_snapshot in snapshot_ids(subject, "documents")

    # Killed after the snapshots expired, before their files were deleted.
    monkeypatch.setattr(LakehouseMaintenance, "_remove_unreferenced", crash)
    with pytest.raises(RuntimeError):
        maintain(subject)
    monkeypatch.undo()
    assert old_snapshot not in snapshot_ids(subject, "documents")
    assert gone <= listing(subject).keys()

    # A writer dies with Iceberg ahead of PostgreSQL.
    monkeypatch.setattr(WriteSession, "abandon", lambda self: None)
    referenced = listing(subject).keys()
    build_document(ingestion, tmp_path / "d.md", "# d\n\nNever committed.", lexical=False)
    with (
        pytest.raises(RuntimeError),
        subject.write("sync", record_run(subject.engine)) as session,
    ):
        with extract.snapshot(subject.engine) as (connection, _):
            found = extract.documents(connection)
        session.replace_all("documents", found, "0" * 64)
        raise RuntimeError("killed")
    monkeypatch.undo()
    # Its metadata files stay: the table's metadata log still names them.
    documents = location(subject, "documents") + "/"
    unrecorded = {
        key
        for key in listing(subject).keys() - referenced
        if key.startswith(documents) and not key.endswith(".metadata.json")
    }
    assert unrecorded

    # The second one differs from a table's location only after its last character.
    stray = ["elsewhere/notes.txt", location(subject, "chunks") + "_old/data/a.parquet"]
    for key in stray:
        put(subject, key)

    # Young files stay, whether or not anything references them.
    patient = configured(subject, orphan_grace_seconds=3600)
    report = maintain(patient)
    assert (report.deleted_files, report.unknown_objects) == (0, 2)
    assert report.expired_snapshots["documents"] >= 1  # the dead writer's, set back first
    assert gone | unrecorded <= listing(subject).keys()

    # A writer that lost its lock deletes nothing: another may be at work.
    before = listing(subject)
    survey = LakehouseMaintenance._survey

    def lose_lock(self: LakehouseMaintenance, history: Any) -> Any:
        found = survey(self, history)
        with self.lakehouse.engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_locks WHERE locktype = 'advisory' "
                    "AND database = (SELECT oid FROM pg_database WHERE datname = "
                    "current_database()) AND (classid::bigint << 32 | objid::bigint) = "
                    "hashtextextended('ragforge.lakehouse:' || current_schema(), 0)"
                )
            )
        return found

    monkeypatch.setattr(LakehouseMaintenance, "_survey", lose_lock)
    with pytest.raises(Exception, match="terminat|closed"):
        maintain(configured(subject, max_attempts=1))
    monkeypatch.undo()
    assert listing(subject) == before

    report = maintain(subject)
    assert report.deleted_files >= len(gone | unrecorded)
    assert report.unknown_objects == 2
    remaining = listing(subject)
    assert not (gone | unrecorded) & remaining.keys()
    assert set(stray) <= remaining.keys()
    assert subject.commit_as_of(cutoff).commit_id == c2.commit_id
    for commit in (c2, c3):
        assert contents(subject, commit) == rows[commit.commit_id]

    # A commit whose snapshot is gone, or a referenced file that is gone, is damage.
    put(subject, location(subject, "chunks") + "/data/orphan.parquet")
    [lost] = files(subject, subject.commit(c2.commit_id), "documents")
    bucket = subject.settings.lakehouse_bucket
    subject.objects.remove_object(bucket, lost)
    before = listing(subject)
    with pytest.raises(ArtifactIntegrityError, match=f"documents is missing a file.*{lost}"):
        maintain(subject)
    with pytest.raises(ArtifactIntegrityError, match="documents is missing a file"):
        maintain(subject, dry_run=True)
    assert listing(subject) == before
    with subject.exclusive():
        table = subject.table("documents")
        table.maintenance.expire_snapshots().by_id(c2.tables["documents"].snapshot_id).commit()
    before = listing(subject)
    with pytest.raises(ArtifactIntegrityError, match="documents no longer has a snapshot"):
        maintain(subject)
    assert listing(subject) == before


def test_a_dry_run_writes_nothing_and_predicts_the_run_that_reclaims_space(
    lakehouse: Lakehouse, ingestion: IngestionService, tmp_path: Path
) -> None:
    subject = configured(
        lakehouse, retention_seconds=0, orphan_grace_seconds=0, compaction_min_files=2
    )
    assert maintain(subject).outcome == "unchanged"  # nothing was ever written
    publish(subject, ingestion, tmp_path, "other")
    reset_control_plane(subject)
    others = listing(subject)  # the tables of another control plane in the same bucket
    commits = [publish(subject, ingestion, tmp_path, name) for name in ("a", "b", "c")]
    head = commits[-1]
    rows = contents(subject, head)
    put(subject, location(subject, "chunks") + "/data/orphan.parquet")
    small = files(subject, head, "chunks")  # partitioned, so their keys contain "="
    state, objects = control_plane(subject), listing(subject)

    dry = maintain(subject, dry_run=True)
    assert (control_plane(subject), listing(subject)) == (state, objects)
    assert (dry.dry_run, dry.run_id, dry.outcome) == (True, None, "created")
    assert dry.expired_commits == [c.commit_id for c in commits]
    assert (dry.deleted_files, dry.deleted_bytes) == (1, 5)

    report = maintain(subject)
    assert report.dry_run is False and report.run_id is not None
    assert report.compacted == dry.compacted
    assert [c for c in report.expired_commits if c <= head.commit_id] == dry.expired_commits
    # The run also expires what its own compaction commits created.
    for table, count in dry.expired_snapshots.items():
        assert report.expired_snapshots[table] >= count
    assert report.expired_snapshots.keys() >= dry.expired_snapshots.keys()
    assert report.deleted_files > dry.deleted_files
    assert not small & listing(subject).keys()
    assert sum(listing(subject).values()) < sum(objects.values())
    [kept] = unexpired(subject)
    assert contents(subject, subject.commit(kept)) == rows

    # Nothing of the other tables was touched, although no grace period protects it.
    assert others.items() <= listing(subject).items()
    assert dry.unknown_objects == report.unknown_objects == len(others)

    after = maintain(subject, dry_run=True)
    assert (after.outcome, after.compacted, after.deleted_files) == ("unchanged", [], 0)
