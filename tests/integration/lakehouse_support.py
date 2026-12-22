"""A small corpus and a one-commit export, for tests that need a filled lakehouse.

`export_all` is not the product's sync (`ragforge.lakehouse.sync`): it has no batches,
retries, or run bookkeeping. Tests of other lakehouse modules use it to stay independent.
"""

from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import pyarrow as pa
from conftest import record_run
from sqlalchemy import Connection

from ragforge.domain.contracts import LakehouseCommit
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse import extract
from ragforge.lakehouse.ledger import SOURCES, pending_entities, record_exports
from ragforge.lakehouse.store import Lakehouse
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.storage.objects import read_verified


def build_document(
    ingestion: IngestionService, path: Path, text: str, *, lexical: bool = True
) -> tuple[UUID, UUID]:
    """Ingest, normalize, chunk, and BM25-index a file. Returns (document, chunk set).

    Building the same path again with other text makes a new current version.
    """

    engine, objects, settings = ingestion.engine, ingestion.objects, ingestion.settings
    path.write_text(text, encoding="utf-8")
    document = ingestion.ingest_file(path).document_id
    normalized = NormalizationService(engine, objects, settings).normalize(document)
    assert normalized.normalization_id is not None
    chunked = ChunkingService(engine, objects, settings).chunk(normalized.normalization_id)
    assert chunked.chunk_set_id is not None
    if lexical:
        LexicalIndexService(engine, settings).index(chunked.chunk_set_id)
    return document, chunked.chunk_set_id


def export_rows(
    lakehouse: Lakehouse, connection: Connection, table: str, entities: Sequence[UUID]
) -> pa.Table:
    if table == "normalized_documents":
        return extract.normalized_documents(
            connection,
            entities,
            lambda uri, sha256, size: read_verified(lakehouse.objects, uri, sha256, size),
        )
    rows: pa.Table = getattr(extract, table)(connection, entities)
    return rows


def export_all(lakehouse: Lakehouse) -> LakehouseCommit:
    """Export everything PostgreSQL has and the lakehouse lacks, in one commit."""

    run = record_run(lakehouse.engine)
    with lakehouse.write("sync", run) as session:
        exported: dict[str, list[UUID]] = {}
        with extract.snapshot(lakehouse.engine) as (connection, moment):
            for name in ("documents", "corpus_sets"):
                rows = getattr(extract, name)(connection)
                digest = extract.content_digest(lakehouse.definitions[name], rows)
                session.replace_all(name, rows, digest)
            for source in SOURCES:
                exported[source.table] = pending_entities(connection, source.table, 100_000)
                session.append(
                    source.table,
                    export_rows(lakehouse, connection, source.table, exported[source.table]),
                )

        def record(connection: Connection, commit_id: int) -> None:
            for table, entities in exported.items():
                record_exports(connection, table, entities, commit_id)

        return session.commit(complete=True, source_time=moment, record=record)
