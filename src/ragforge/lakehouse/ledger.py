"""Which control-plane records the lakehouse still has to export.

This module only runs SQL, so the metrics endpoint can use it without the `lakehouse` extra.

A record is exported once, when it can no longer change, and `lakehouse_exports` remembers it.
A timestamp watermark could not replace the ledger: `created_at` is set when a transaction
starts, so a slow transaction can commit a record older than one already exported.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import Connection, text


@dataclass(frozen=True)
class Source:
    """The control-plane records behind one history table; a record can span many rows."""

    table: str
    """The Iceberg table, and the `table_name` of the ledger rows."""
    relation: str
    key: str
    order: str
    where: str = "TRUE"


# Lakehouse runs are left out of the facts: exporting the run that exports would give every
# sync something new to export.
SOURCES: tuple[Source, ...] = (
    Source("normalized_documents", "normalized_documents", "normalization_id", "created_at"),
    Source("chunks", "chunk_sets", "chunk_set_id", "created_at"),
    Source("embeddings", "embedding_sets", "embedding_set_id", "created_at"),
    Source(
        "pipeline_facts",
        "pipeline_runs",
        "run_id",
        "finished_at",
        "s.status IN ('succeeded', 'failed') AND COALESCE(s.stage, '') NOT LIKE 'lakehouse%'",
    ),
    Source("evaluation_results", "evaluation_runs", "evaluation_run_id", "created_at"),
)
_BY_TABLE = {source.table: source for source in SOURCES}


def _pending(source: Source) -> str:
    return (
        f"FROM {source.relation} s WHERE {source.where} AND NOT EXISTS ("
        f"SELECT 1 FROM lakehouse_exports x WHERE x.table_name = '{source.table}' "
        f"AND x.entity_id = s.{source.key})"
    )


def pending_entities(
    connection: Connection, table: str, limit: int, exclude: Sequence[UUID] = ()
) -> list[UUID]:
    """IDs of up to `limit` records not exported to `table`, oldest first."""

    source = _BY_TABLE[table]
    rows = connection.execute(
        text(
            f"SELECT s.{source.key} {_pending(source)} "
            f"AND NOT (s.{source.key} = ANY(CAST(:exclude AS uuid[]))) "
            f"ORDER BY s.{source.order}, s.{source.key} LIMIT :limit"
        ),
        {"limit": limit, "exclude": list(exclude)},
    )
    return [UUID(str(row[0])) for row in rows]


def pending_counts(connection: Connection) -> dict[str, int]:
    """How many records each history table is missing."""

    return {
        source.table: int(connection.scalar(text(f"SELECT count(*) {_pending(source)}")) or 0)
        for source in SOURCES
    }


def record_exports(
    connection: Connection, table: str, entities: Sequence[UUID], commit_id: int
) -> None:
    """Remember that `commit_id` exported these records, in the transaction that commits it."""

    if entities:
        connection.execute(
            text(
                "INSERT INTO lakehouse_exports (table_name, entity_id, commit_id) "
                "SELECT :table, entity, :commit FROM unnest(CAST(:entities AS uuid[])) AS entity"
            ),
            {"table": _BY_TABLE[table].table, "commit": commit_id, "entities": list(entities)},
        )
