"""Evolving and backfilling a filled lakehouse, without dropping or recreating a table."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import count
from pathlib import Path
from typing import Any
from uuid import UUID

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from sqlalchemy import text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from conftest import record_run
from lakehouse_support import build_document, export_all
from pyiceberg.types import DoubleType, IntegerType, LongType

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ConflictError
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse import extract
from ragforge.lakehouse.evolution import (
    BACKFILL_STAGE,
    EVOLUTION_STAGE,
    LakehouseEvolution,
    TableEvolution,
)
from ragforge.lakehouse.store import Lakehouse, WriteSession
from ragforge.lakehouse.tables import TABLES, Column, Evolution, TableDefinition, count_words

pytestmark = pytest.mark.integration

TABLE = "normalized_documents"


def deployment(lakehouse: Lakehouse, definitions: Sequence[TableDefinition]) -> Lakehouse:
    """Code with these table definitions, on the same lakehouse."""

    return Lakehouse(lakehouse.engine, lakehouse.objects, lakehouse.settings, definitions)


@pytest.fixture
def before(lakehouse: Lakehouse) -> Lakehouse:
    """The deployment before any evolution."""

    return deployment(lakehouse, [table.at_version(1) for table in TABLES])


def add_document(ingestion: IngestionService, directory: Path, name: str, month: str) -> UUID:
    """A document whose Silver artifact and chunks date from `month`. Returns its chunk set."""

    body = f"# {name}\n\nThe {name} note has\ta few   words" + " about retention" * len(name)
    document, chunk_set = build_document(ingestion, directory / f"{name}.md", body, lexical=False)
    with ingestion.engine.begin() as connection:
        for relation in ("normalized_documents", "chunk_sets"):
            connection.execute(
                text(f"UPDATE {relation} SET created_at = :at WHERE document_id = :document"),
                {"at": f"{month}-15T12:00:00Z", "document": document},
            )
    return chunk_set


def head(lakehouse: Lakehouse) -> LakehouseCommit:
    commit = lakehouse.head()
    assert commit is not None
    return commit


def rows(lakehouse: Lakehouse, commit: LakehouseCommit, name: str = TABLE) -> list[dict[str, Any]]:
    key = [(column, "ascending") for column in lakehouse.definitions[name].key]
    found: list[dict[str, Any]] = lakehouse.read(commit, name).sort_by(key).to_pylist()
    return found


def data_files(lakehouse: Lakehouse, commit: LakehouseCommit) -> dict[str, set[str]]:
    return {
        part.label: {
            task.file.file_path for task in lakehouse.scan(commit, TABLE, part.where).plan_files()
        }
        for part in lakehouse.partitions(commit, TABLE)
    }


def without(found: list[dict[str, Any]], *columns: str) -> list[dict[str, Any]]:
    return [{k: v for k, v in row.items() if k not in columns} for row in found]


def word_counts(lakehouse: Lakehouse, commit: LakehouseCommit) -> dict[str, list[int | None]]:
    """The `word_count` values of each monthly partition."""

    return {
        part.label: lakehouse.read(commit, TABLE, part.where).column("word_count").to_pylist()
        for part in lakehouse.partitions(commit, TABLE)
    }


def fail_commit(monkeypatch: pytest.MonkeyPatch, number: int, error: Exception) -> None:
    """Raise `error` in place of the `number`-th lakehouse commit from now, only once."""

    commit: Callable[..., LakehouseCommit] = WriteSession.commit
    seen = count(1)

    def failing(session: WriteSession, **arguments: Any) -> LakehouseCommit:
        if next(seen) == number:
            raise error
        return commit(session, **arguments)

    monkeypatch.setattr(WriteSession, "commit", failing)


def test_a_filled_lakehouse_evolves_and_backfills_without_a_reset(
    lakehouse: Lakehouse, before: Lakehouse, ingestion: IngestionService, tmp_path: Path
) -> None:
    evolution = LakehouseEvolution(lakehouse)
    assert evolution.evolve().outcome == "unchanged"
    assert evolution.backfill().outcome == "unchanged"
    assert evolution.outdated_rows() == {}
    assert lakehouse.head() is None
    with lakehouse.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM iceberg_tables")) == 0

    for name, month in (("alpha", "2026-01"), ("beta", "2026-02"), ("gamma", "2026-03")):
        add_document(ingestion, tmp_path, name, month)
    first = export_all(before)
    assert first.tables[TABLE].schema_version == 1
    add_document(ingestion, tmp_path, "delta", "2026-01")

    # The new code writes nothing until the tables have evolved.
    with pytest.raises(ConflictError, match="ragforge lakehouse evolve"):
        export_all(lakehouse)
    with pytest.raises(ConflictError, match="ragforge lakehouse evolve"):
        evolution.backfill()
    assert lakehouse.head() == first

    report = evolution.evolve()
    second = head(lakehouse)
    assert report.outcome == "created" and report.commit_id == second.commit_id
    assert report.tables == [TableEvolution(table=TABLE, from_version=1, to_version=2)]
    assert second.operation == "evolve"
    assert second.tables[TABLE].table_uuid == first.tables[TABLE].table_uuid
    assert second.tables[TABLE].schema_version == 2
    assert data_files(lakehouse, second) == data_files(lakehouse, first)
    for name in set(first.tables) - {TABLE}:
        assert second.tables[name].snapshot_id == first.tables[name].snapshot_id, name
    assert "word_count" not in lakehouse.read(first, TABLE).column_names
    assert [row["word_count"] for row in rows(lakehouse, second)] == [None] * 3

    repeated = evolution.evolve()
    assert (repeated.outcome, repeated.commit_id, repeated.tables) == ("unchanged", None, [])
    assert lakehouse.head() == second

    third = export_all(lakehouse)
    [new] = [row for row in rows(lakehouse, third) if row["record_version"] == 2]
    assert new["word_count"] == count_words(new["text"])
    assert evolution.outdated_rows() == {TABLE: 3}

    other = evolution.backfill(["chunks"])
    assert (other.outcome, other.partitions, other.remaining) == ("unchanged", [], {TABLE: 3})
    for wrong in ("documents", "missing"):
        with pytest.raises(ValueError, match=wrong):
            evolution.backfill([wrong])
    with pytest.raises(ValueError, match="max_partitions"):
        evolution.backfill(max_partitions=0)

    old = rows(lakehouse, third)
    files = data_files(lakehouse, third)
    limited = evolution.backfill(max_partitions=1)
    partial = head(lakehouse)
    [january] = limited.partitions
    assert (january.table, january.partition, january.rows) == (TABLE, "2026-01", 1)
    assert january.commit_id == partial.commit_id and partial.operation == "backfill"
    assert limited.outcome == "created" and limited.remaining == {TABLE: 2}
    changed = data_files(lakehouse, partial)
    assert changed["2026-01"].isdisjoint(files["2026-01"])
    assert (changed["2026-02"], changed["2026-03"]) == (files["2026-02"], files["2026-03"])

    resumed = evolution.backfill()
    final = head(lakehouse)
    assert [(p.partition, p.rows) for p in resumed.partitions] == [("2026-02", 1), ("2026-03", 1)]
    assert resumed.remaining == {} == evolution.outdated_rows()
    filled = rows(lakehouse, final)
    assert [row["word_count"] for row in filled] == [count_words(row["text"]) for row in filled]
    assert {row["record_version"] for row in filled} == {2}
    # Everything else is as it was, including the commit that first exported each row.
    assert without(filled, "word_count", "record_version") == without(
        old, "word_count", "record_version"
    )
    assert rows(lakehouse, third) == old
    assert "word_count" not in lakehouse.read(first, TABLE).column_names

    again = evolution.backfill()
    assert (again.outcome, again.partitions, again.remaining) == ("unchanged", [], {})
    assert lakehouse.head() == final
    table = lakehouse.table(TABLE)
    snapshot = table.current_snapshot()
    assert snapshot is not None and snapshot.snapshot_id == final.tables[TABLE].snapshot_id
    assert table.metadata.table_uuid == first.tables[TABLE].table_uuid
    assert table.metadata.snapshot_by_id(first.tables[TABLE].snapshot_id) is not None
    with lakehouse.engine.connect() as connection:
        found = connection.execute(
            text(
                "SELECT stage, status, count(*) FROM pipeline_runs WHERE stage = ANY(:stages) "
                "GROUP BY stage, status ORDER BY stage, status"
            ),
            {"stages": [EVOLUTION_STAGE, BACKFILL_STAGE]},
        ).all()
    assert [tuple(row) for row in found] == [
        (BACKFILL_STAGE, "failed", 1),
        (BACKFILL_STAGE, "succeeded", 5),
        (EVOLUTION_STAGE, "succeeded", 3),
    ]


def test_a_stopped_backfill_keeps_finished_partitions_and_resumes(
    lakehouse: Lakehouse,
    before: Lakehouse,
    ingestion: IngestionService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    months = ["2026-01", "2026-02", "2026-03", "2026-04"]
    for number, month in enumerate(months):
        add_document(ingestion, tmp_path, f"note-{number}", month)
    export_all(before)
    slept: list[float] = []
    evolution = LakehouseEvolution(lakehouse, sleep=slept.append)
    evolution.evolve()
    by_age = sorted(rows(lakehouse, head(lakehouse)), key=lambda row: row["created_at"])
    words = {month: [count_words(row["text"])] for month, row in zip(months, by_age, strict=True)}

    # The second partition is rewritten in Iceberg, and then its commit fails.
    fail_commit(monkeypatch, 2, RuntimeError("killed"))
    with pytest.raises(RuntimeError):
        evolution.backfill()
    monkeypatch.undo()
    stopped = head(lakehouse)
    assert word_counts(lakehouse, stopped) == {
        month: words[month] if month == "2026-01" else [None] for month in months
    }
    snapshot = lakehouse.table(TABLE).current_snapshot()
    assert snapshot is not None and snapshot.snapshot_id == stopped.tables[TABLE].snapshot_id
    assert evolution.outdated_rows() == {TABLE: 3}

    # A storage failure is retried, and what the first attempt committed counts to the limit.
    fail_commit(monkeypatch, 2, ConnectionError("storage went away"))
    resumed = evolution.backfill(max_partitions=2)
    monkeypatch.undo()
    assert [part.partition for part in resumed.partitions] == ["2026-02", "2026-03"]
    assert resumed.remaining == {TABLE: 1} and len(slept) == 1

    assert [part.partition for part in evolution.backfill().partitions] == ["2026-04"]
    assert word_counts(lakehouse, head(lakehouse)) == words


def test_evolving_again_repairs_a_crash_before_the_commit(
    lakehouse: Lakehouse,
    before: Lakehouse,
    ingestion: IngestionService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_document(ingestion, tmp_path, "alpha", "2026-01")
    first = export_all(before)
    evolution = LakehouseEvolution(lakehouse)

    # A killed process sets nothing back.
    fail_commit(monkeypatch, 1, RuntimeError("killed"))
    monkeypatch.setattr(WriteSession, "abandon", lambda self: None)
    with pytest.raises(RuntimeError):
        evolution.evolve()
    monkeypatch.undo()
    assert "word_count" in lakehouse.table(TABLE).schema().as_arrow().names
    assert lakehouse.head() == first
    with pytest.raises(ConflictError, match="ragforge lakehouse evolve"):
        evolution.backfill()
    # After a rollback, the old release does not know the new column, and says so.
    unaware = lakehouse.read(first, TABLE).drop_columns(["commit_id", "record_version"])
    with (
        pytest.raises(ConflictError, match="later schema version"),
        before.write("sync", record_run(lakehouse.engine)) as session,
    ):
        session.append(TABLE, unaware)
    assert lakehouse.head() == first

    report = evolution.evolve()
    assert report.tables == [TableEvolution(table=TABLE, from_version=1, to_version=2)]
    second = head(lakehouse)
    assert second.tables[TABLE].schema_version == 2
    assert lakehouse.table(TABLE).schema().as_arrow().names.count("word_count") == 1
    assert data_files(lakehouse, second) == data_files(lakehouse, first)
    assert [row["word_count"] for row in rows(lakehouse, second)] == [None]
    assert [part.rows for part in evolution.backfill().partitions] == [1]
    add_document(ingestion, tmp_path, "beta", "2026-01")
    with pytest.raises(ConflictError, match="use the release that evolved it"):
        export_all(before)


def _words(chunks: pa.Table) -> Mapping[str, Any]:
    counts = [count_words(value) for value in chunks.column("text").to_pylist()]
    return {"word_count": pa.array(counts, pa.int32())}


def _words_per_token(chunks: pa.Table) -> Mapping[str, Any]:
    words = chunks.column("word_count").cast(pa.float64())
    return {"words_per_token": pc.divide(words, chunks.column("token_count"))}


def test_later_evolutions_apply_to_rows_of_every_older_version(
    lakehouse: Lakehouse, ingestion: IngestionService, tmp_path: Path
) -> None:
    """A made-up history of `chunks`: version 2 adds a column, version 3 widens and derives."""

    chunks = next(table for table in TABLES if table.name == "chunks")
    adds_words = Evolution(
        reason="Count words.",
        add=(Column("word_count", IntegerType(), "Words", required=False),),
        derive=_words,
    )
    adds_ratio = Evolution(
        reason="Compare words with tokens.",
        widen={"word_count": LongType(), "token_count": LongType()},
        add=(Column("words_per_token", DoubleType(), "Words per token", required=False),),
        derive=_words_per_token,
    )
    version_2, version_3 = (
        deployment(
            lakehouse,
            [replace(chunks, evolutions=steps) if t.name == "chunks" else t for t in TABLES],
        )
        for steps in ((adds_words,), (adds_words, adds_ratio))
    )

    add_document(ingestion, tmp_path, "alpha", "2026-01")
    export_all(lakehouse)
    LakehouseEvolution(version_2).evolve()
    later = add_document(ingestion, tmp_path, "beta", "2026-01")
    # A version 2 writer: it supplies `word_count`, marked so that deriving it again would show.
    with version_2.write("sync", record_run(lakehouse.engine)) as session:
        with extract.snapshot(lakehouse.engine) as (connection, _):
            found = extract.chunks(connection, [later])
        marked = [count_words(value) + 1000 for value in found.column("text").to_pylist()]
        session.append("chunks", found.append_column("word_count", pa.array(marked, pa.int32())))
        session.commit()

    evolution = LakehouseEvolution(version_3)
    report = evolution.evolve()
    assert report.tables == [TableEvolution(table="chunks", from_version=2, to_version=3)]
    old = rows(version_3, head(version_3), "chunks")
    assert {row["record_version"] for row in old} == {1, 2}
    assert evolution.outdated_rows() == {"chunks": len(old)}

    result = evolution.backfill()
    assert [(p.table, p.partition, p.rows) for p in result.partitions] == [
        ("chunks", "2026-01", len(old))
    ]
    assert result.remaining == {}
    filled = rows(version_3, head(version_3), "chunks")
    for row, was in zip(filled, old, strict=True):
        extra = 1000 if was["record_version"] == 2 else 0
        assert row["word_count"] == count_words(row["text"]) + extra
        assert row["words_per_token"] == row["word_count"] / row["token_count"]
        assert row["record_version"] == 3
    added = ("word_count", "words_per_token", "record_version")
    assert without(filled, *added) == without(old, *added)
