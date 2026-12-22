"""SQL over a lakehouse commit: which tables a statement reads, and what it cannot do."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

import duckdb

from ragforge.lakehouse.query import open_session, query, referenced_tables
from ragforge.lakehouse.tables import TABLE_NAMES


def fake_lakehouse(loaded: list[str]) -> Any:
    """Stands in for `Lakehouse`: every table has one row, and loads are recorded."""

    def load(duck: Any, commit: Any, name: str, target: str) -> int:
        loaded.append(name)
        duck.execute(
            f"CREATE TABLE {target} AS SELECT '{name}' AS name, "
            "timestamptz '2026-01-01 03:00:00+03' AS moment"
        )
        return 1

    return SimpleNamespace(definitions=dict.fromkeys(TABLE_NAMES), load=load)


@pytest.mark.parametrize(
    ("sql", "tables"),
    [
        ("SELECT 1", set()),
        ("FROM Chunks", {"chunks"}),
        ("SELECT * FROM main.documents JOIN chunks USING (document_id)", {"documents", "chunks"}),
        (
            "SELECT (SELECT count(*) FROM embeddings) FROM documents "
            "WHERE EXISTS (SELECT 1 FROM chunks) UNION ALL SELECT 1 FROM pipeline_facts",
            {"embeddings", "documents", "chunks", "pipeline_facts"},
        ),
        ("WITH d AS (SELECT * FROM documents) SELECT * FROM d", {"documents"}),
        ("DESCRIBE corpus_sets", {"corpus_sets"}),
        ("SHOW TABLES", set(TABLE_NAMES)),
        ("SELECT 'chunks' AS documents FROM range(3)", set()),
    ],
)
def test_a_statement_reads_the_lakehouse_tables_it_names(sql: str, tables: set[str]) -> None:
    assert referenced_tables(sql) == tables


def test_only_the_tables_a_query_names_are_loaded() -> None:
    loaded: list[str] = []
    result = query(fake_lakehouse(loaded), "SELECT name FROM documents", commit=None)
    assert result.to_pylist() == [{"name": "documents"}]
    assert loaded == ["documents"]


def test_timestamps_come_back_in_utc_whatever_the_machine_zone_is() -> None:
    sql = "SELECT moment, date_trunc('day', moment) AS day FROM chunks"
    result = query(fake_lakehouse([]), sql, commit=None)
    assert str(result.schema.field("moment").type) == "timestamp[us, tz=UTC]"
    [row] = result.to_pylist()
    assert (row["moment"].hour, row["day"].day, row["day"].hour) == (0, 1, 0)


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "DELETE FROM chunks",
        "CREATE TABLE t AS SELECT 1",
        "COPY chunks TO 'out.csv'",
        "INSTALL httpfs",
        "LOAD httpfs",
        "ATTACH 'other.db'",
        "SET enable_external_access = true",
        "PRAGMA version",
        "EXPLAIN SELECT 1",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE chunks",
    ],
)
def test_anything_but_one_select_statement_is_refused(sql: str) -> None:
    loaded: list[str] = []
    with pytest.raises(ValueError, match="exactly one SELECT statement"):
        query(fake_lakehouse(loaded), sql, commit=None)
    assert loaded == []


def test_errors_in_the_sql_are_value_errors_with_duckdbs_message() -> None:
    lakehouse = fake_lakehouse([])
    with pytest.raises(ValueError, match="syntax error"):
        query(lakehouse, "SELEC 1", commit=None)
    with pytest.raises(ValueError, match='column "missing" not found'):
        query(lakehouse, "SELECT missing FROM chunks", commit=None)
    with pytest.raises(ValueError, match="Could not convert") as raised:
        query(lakehouse, "SELECT CAST(name AS integer) FROM chunks", commit=None)
    assert "lakehouse tables:" not in str(raised.value)


def test_an_unknown_table_is_answered_with_the_tables_there_are() -> None:
    with pytest.raises(ValueError, match="chunk does not exist") as raised:
        query(fake_lakehouse([]), "SELECT * FROM chunk", commit=None)
    assert f"lakehouse tables: {', '.join(sorted(TABLE_NAMES))}" in str(raised.value)
    with (
        pytest.raises(ValueError, match="unknown lakehouse tables: nothing"),
        open_session(fake_lakehouse([]), None, ["nothing"]),
    ):
        pass


def test_a_statement_cannot_reach_files_the_network_or_extensions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "secret.csv").write_text("password\nhunter2\n", encoding="utf-8")
    # DuckDB's default temporary directory, which it would let a statement read.
    (tmp_path / ".tmp").mkdir()
    (tmp_path / ".tmp" / "secret.txt").write_text("hunter2", encoding="utf-8")
    lakehouse = fake_lakehouse([])
    for sql in (
        "SELECT * FROM read_csv('secret.csv')",
        "SELECT * FROM 'secret.csv'",
        "SELECT content FROM read_text('.tmp/secret.txt')",
        "SELECT * FROM glob('*')",
        "SELECT * FROM read_csv('https://example.com/data.csv')",
    ):
        with pytest.raises(ValueError, match="Permission Error|disabled"):
            query(lakehouse, sql, commit=None)
    with open_session(lakehouse, None) as duck:
        for sql in (
            "COPY chunks TO 'out.csv'",
            "INSTALL httpfs",
            "LOAD httpfs",
            "ATTACH 'other.db'",
            "SET enable_external_access = true",
            "SET temp_directory = '.'",
        ):
            with pytest.raises(duckdb.Error):
                duck.execute(sql)
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "other.db").exists()
