"""SQL over one lakehouse commit, in a DuckDB database that lives for one session.

The tables a statement needs are copied into an in-memory DuckDB database as the commit
recorded them. After that, external access is switched off and the configuration is locked,
so SQL can only see those copies: it cannot read local files, reach the network, or load an
extension. DuckDB always allows its own temporary directory, which by default is `.tmp` below
the working directory, so each session gets an empty one of its own.

The session's time zone is UTC, so that an answer does not depend on the machine's zone.
"""

from collections.abc import Collection, Iterator
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import Any

import duckdb
import orjson
import pyarrow as pa

from ragforge.domain.contracts import LakehouseCommit
from ragforge.lakehouse.store import Lakehouse
from ragforge.lakehouse.tables import TABLE_NAMES

_ONE_SELECT = "a query must be exactly one SELECT statement (WITH is allowed)"


def referenced_tables(sql: str) -> set[str]:
    """The lakehouse tables a SELECT statement reads.

    A common table expression that has the name of a lakehouse table counts as a read of
    that table too: loading one table too many changes no answer, loading one too few would.
    """

    with duckdb.connect() as parser:
        row = parser.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()
    assert row is not None
    tree = orjson.loads(row[0])
    if tree["error"]:
        # "not implemented" is a statement that is no query, or a PRAGMA run as one.
        not_a_query = tree["error_type"] == "not implemented"
        raise ValueError(_ONE_SELECT if not_a_query else tree["error_message"])
    found: set[str] = set()
    pending: list[Any] = [tree["statements"]]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            pending.extend(node.values())
            if node.get("type") == "BASE_TABLE":
                found.add(node["table_name"].lower())
            elif node.get("type") == "SHOW_REF" and node["query"] is None:  # SHOW TABLES
                found.update(TABLE_NAMES)
    return found & set(TABLE_NAMES)


@contextmanager
def open_session(
    lakehouse: Lakehouse, commit: LakehouseCommit, tables: Collection[str] | None = None
) -> Iterator[duckdb.DuckDBPyConnection]:
    """A DuckDB connection that holds `tables` (default: all) as of `commit`, and nothing else."""

    names = set(lakehouse.definitions if tables is None else tables)
    if unknown := names - set(lakehouse.definitions):
        raise ValueError(
            f"unknown lakehouse tables: {', '.join(sorted(unknown))}; {_available(lakehouse)}"
        )
    with TemporaryDirectory(prefix="ragforge-duckdb-") as spill:
        duck = duckdb.connect(config={"temp_directory": spill})
        try:
            duck.execute("SET TimeZone = 'UTC'")
            for name in sorted(names):
                lakehouse.load(duck, commit, name, name)
            duck.execute("SET enable_external_access = false")
            duck.execute("SET lock_configuration = true")
            yield duck
        finally:
            duck.close()


def query(lakehouse: Lakehouse, sql: str, commit: LakehouseCommit) -> pa.Table:
    """The result of one SELECT statement over the tables as of `commit`."""

    statement = _select(sql)
    with open_session(lakehouse, commit, referenced_tables(sql)) as duck:
        try:
            return duck.execute(statement).to_arrow_table()
        except duckdb.Error as error:
            message = str(error)
            if message.startswith("Catalog Error: Table with name"):
                message = f"{message}\n{_available(lakehouse)}"
            raise ValueError(message) from error


def _select(sql: str) -> duckdb.Statement:
    with duckdb.connect() as parser:
        try:
            statements = parser.extract_statements(sql)
        except duckdb.Error as error:
            raise ValueError(str(error)) from error
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError(_ONE_SELECT)
    return statements[0]


def _available(lakehouse: Lakehouse) -> str:
    return f"lakehouse tables: {', '.join(sorted(lakehouse.definitions))}"
