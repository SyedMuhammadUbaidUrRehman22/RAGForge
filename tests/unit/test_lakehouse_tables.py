"""The table registry keeps its promises: additive evolution, stable field IDs, usable keys."""

import hashlib
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

import pytest
from sqlalchemy import Connection

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from pyiceberg.table.metadata import new_table_metadata
from pyiceberg.table.sorting import UNSORTED_SORT_ORDER
from pyiceberg.types import IntegerType, LongType, TimestamptzType

from ragforge.domain.contracts import NormalizedDocument
from ragforge.lakehouse import extract
from ragforge.lakehouse.tables import TABLES, WIDENINGS, Column, Evolution, TableDefinition

BY_NAME = {table.name: table for table in TABLES}
every_table = pytest.mark.parametrize("table", TABLES, ids=lambda table: table.name)


def optional(name: str) -> Column:
    return Column(name, LongType(), "A new column", required=False)


def test_an_evolution_adds_optional_columns_or_widens() -> None:
    with pytest.raises(ValueError, match="add or widen"):
        Evolution(reason="nothing")
    with pytest.raises(ValueError, match="required"):
        Evolution(reason="breaks old writers", add=(Column("late", LongType(), "Late"),))


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (Evolution("again", add=(optional("chunk_id"),)), "already exists"),
        (Evolution("narrow", widen={"token_count": IntegerType()}), "cannot be widened"),
        (Evolution("retype", widen={"text": LongType()}), "cannot be widened"),
        (Evolution("unknown", widen={"missing": LongType()}), "cannot be widened"),
    ],
)
def test_a_table_refuses_an_evolution_that_would_change_old_data(
    step: Evolution, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        replace(BY_NAME["chunks"], evolutions=(step,))


@every_table
def test_every_version_only_adds_to_the_one_before(table: TableDefinition) -> None:
    for version in range(2, table.version + 1):
        older = table.at_version(version - 1).current_columns()
        newer = table.at_version(version).current_columns()
        for old, new in zip(older, newer, strict=False):
            assert (new.name, new.required) == (old.name, old.required)
            assert new.type == old.type or (type(old.type), type(new.type)) in WIDENINGS
        assert not any(column.required for column in newer[len(older) :])


@every_table
def test_schema_numbers_fields_as_the_catalog_does(table: TableDefinition) -> None:
    """A partition spec names its source by ID, so the IDs must survive table creation."""

    created = new_table_metadata(
        table.schema(), table.partition_spec(), UNSORTED_SORT_ORDER, "s3://bucket/table", {}
    )
    assert created.schema() == table.schema()
    assert created.spec().fields == table.partition_spec().fields


@every_table
def test_every_table_is_described_and_keyed_on_its_own_columns(table: TableDefinition) -> None:
    # Keys and sort columns exist from version 1, which an old deployment still writes.
    columns = {column.name: column for column in table.columns}
    assert table.description
    assert table.key and set(table.key) <= set(columns)
    assert table.sort and set(table.sort) <= set(columns)
    if table.partition:
        source = columns[table.partition[0]]
        assert source.required and source.type == TimestamptzType()


@every_table
def test_every_added_column_can_be_derived(table: TableDefinition) -> None:
    assert all(step.derive for step in table.evolutions if step.add)


class OneRow:
    """Stands in for the connection and result of a query that finds one record."""

    def __init__(self, row: dict[str, object]) -> None:
        self.row = row

    def execute(self, *_: object) -> "OneRow":
        return self

    def mappings(self) -> list[dict[str, object]]:
        return [self.row]


def test_a_backfill_derives_what_the_export_writes_for_new_rows() -> None:
    table = BY_NAME["normalized_documents"]
    body = "  Words are split\ton any\n\nwhitespace,\u00a0not-on hyphens.  "
    digest = hashlib.sha256(body.encode()).hexdigest()
    artifact = NormalizedDocument(
        normalization_id=uuid4(),
        document_id=uuid4(),
        version_id=uuid4(),
        source="filesystem",
        source_uri="file:///guide.md",
        mime_type="text/markdown",
        content_sha256=digest,
        title="Guide",
        text=body,
        text_sha256=digest,
        parser_version="markdown@1",
        schema_version="1",
        fingerprint=digest,
    )
    record = OneRow(
        {
            **artifact.model_dump(include={"normalization_id", "document_id", "version_id"}),
            "run_id": uuid4(),
            "parser_version": artifact.parser_version,
            "schema_version": artifact.schema_version,
            "fingerprint": digest,
            "title": artifact.title,
            "language": None,
            "metadata": {},
            "char_count": len(body),
            "text_sha256": digest,
            "storage_uri": "s3://silver/guide.json",
            "artifact_sha256": digest,
            "artifact_bytes": 1,
            "created_at": datetime(2026, 1, 1, tzinfo=UTC),
        }
    )
    written = extract.normalized_documents(
        cast(Connection, record),
        [artifact.normalization_id],
        lambda *_: artifact.model_dump_json().encode(),
    )

    for version, step in enumerate(table.evolutions, start=2):
        assert step.derive is not None
        rows = written.select(table.at_version(version - 1).arrow_schema().names)
        derived = step.derive(rows)
        assert set(derived) == {column.name for column in step.add}
        for name, values in derived.items():
            assert values.to_pylist() == written.column(name).to_pylist()
    assert written.column("word_count").to_pylist() == [8]


def test_a_table_can_be_taken_back_to_an_earlier_version() -> None:
    table = BY_NAME["normalized_documents"]
    first = table.at_version(1)
    assert first.version == 1 and first.evolutions == ()
    assert "word_count" not in first.arrow_schema().names
    assert "word_count" in table.arrow_schema().names
    assert table.at_version(table.version) == table
    for version in (0, table.version + 1):
        with pytest.raises(ValueError, match="no schema version"):
            table.at_version(version)
