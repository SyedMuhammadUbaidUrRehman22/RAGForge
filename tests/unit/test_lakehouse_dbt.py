"""The dbt project stays in step with the lakehouse tables, without running dbt."""

import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")
pytest.importorskip("dbt.adapters.duckdb", reason="needs the lakehouse extra")

import duckdb
import yaml

from ragforge.lakehouse.tables import TABLES, count_words
from ragforge.lakehouse.validation import (
    PROJECT,
    CheckFailure,
    LakehouseChecksFailedError,
    ValidationReport,
)


def parsed(relative: str) -> Any:
    return yaml.safe_load((PROJECT / relative).read_text(encoding="utf-8"))


def sources() -> dict[str, Any]:
    [raw] = parsed("models/sources.yml")["sources"]
    assert raw["name"] == "raw"
    return {table["name"]: table for table in raw["tables"]}


def test_every_project_file_parses() -> None:
    files = sorted(PROJECT.rglob("*.yml"))
    relative = {file.relative_to(PROJECT).as_posix() for file in files}
    assert {"dbt_project.yml", "profiles.yml", "models/sources.yml"} <= relative
    for file in files:
        assert yaml.safe_load(file.read_text(encoding="utf-8")), file
    project = parsed("dbt_project.yml")
    assert project["profile"] in parsed("profiles.yml")
    for directory in project["model-paths"] + project["macro-paths"] + project["test-paths"]:
        assert any((PROJECT / directory).glob("*.sql")), directory


def test_every_table_is_a_source_with_every_current_column_documented() -> None:
    declared = sources()
    assert set(declared) == {table.name for table in TABLES} | {"lakehouse_commit"}
    for table in TABLES:
        columns = {column["name"]: column for column in declared[table.name]["columns"]}
        assert list(columns) == [column.name for column in table.current_columns()], table.name
        for column in table.current_columns():
            assert columns[column.name]["description"] == column.doc, column.name
            tests = columns[column.name].get("data_tests", [])
            assert ("not_null" in tests) == column.required, f"{table.name}.{column.name}"


def test_every_table_key_has_a_uniqueness_test() -> None:
    declared = sources()
    for table in TABLES:
        source = declared[table.name]
        unique = [
            (column["name"],)
            for column in source["columns"]
            if "unique" in column.get("data_tests", [])
        ]
        unique += [
            tuple(test["unique_key"]["arguments"]["columns"])
            for test in source.get("data_tests", [])
            if "unique_key" in test
        ]
        assert table.key in unique, table.name


def test_every_model_is_described() -> None:
    documented = {model["name"]: model for model in parsed("models/models.yml")["models"]}
    assert set(documented) == {file.stem for file in (PROJECT / "models").glob("*.sql")}
    for model in documented.values():
        assert model["description"]
        assert all(column["description"] for column in model["columns"]), model["name"]


def test_the_word_count_check_splits_on_exactly_pythons_whitespace() -> None:
    whitespace = parsed("dbt_project.yml")["vars"]["whitespace"]
    with duckdb.connect() as connection:
        matched = connection.execute(
            "SELECT code FROM range(1, 1114112) AS points(code) "
            "WHERE (code < 55296 OR code > 57343) "
            "AND regexp_matches(chr(code::INTEGER), ?) ORDER BY code",
            [f"[{whitespace}]"],
        ).fetchall()
        assert [code for (code,) in matched] == [
            code for code in range(1, 0x110000) if chr(code).isspace()
        ]
        macro = (PROJECT / "macros/word_count.sql").read_text(encoding="utf-8")
        expression = re.search(r"len\(regexp_extract_all\(.*\)\)", macro)
        assert expression is not None
        sql = expression[0].replace("{{ column }}", "?").replace('{{ var("whitespace") }}', "{}")
        for sample in ("", "  \n ", "one", "a\u00a0b\u2028c\u3000d\x1ce\u200bf", " x  y\tz "):
            row = connection.execute(f"SELECT {sql.replace('{}', whitespace)}", [sample]).fetchone()
            assert row == (count_words(sample),), repr(sample)


def test_the_error_of_a_failed_validation_names_at_most_ten_checks(tmp_path: Path) -> None:
    failures = [
        CheckFailure(check=f"check_{n:02}", status="fail", failures=1, message="secret text")
        for n in range(12)
    ]
    report = ValidationReport(
        run_id=uuid4(),
        commit_id=7,
        models=0,
        checks=12,
        failures=failures,
        duckdb_path=str(tmp_path / "a.duckdb"),
    )
    error = LakehouseChecksFailedError(report)
    assert error.report == report
    assert str(error).startswith("12 lakehouse checks failed on commit 7: check_00, check_01, ")
    assert str(error).endswith("check_09")
    assert "secret text" not in str(error)
