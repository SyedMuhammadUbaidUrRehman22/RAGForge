"""Garbage collection of shared vectors and lexical postings (ADR-015).

Vectors (`embedding_vectors`) and lexical texts with their postings are
content-addressed and shared (ADR-011, ADR-012). Nothing references one
directly: an embedding set uses the vectors of its model whose text digests
appear among its chunks, and a lexical index set uses the texts of its analyzer
in the same way. The pipeline never deletes a set, so without collection every
superseded version and deleted document keeps its vectors and postings forever.

Collection has two steps:

1. An embedding set or lexical index set is inactive when its chunk set belongs
   to a deleted document or a superseded version. It is collected once neither
   the document nor the set has changed for the retention period, so a version
   restored soon after it was replaced still has its sets. If a collected
   version becomes current again, the pipeline rebuilds its sets, embedding or
   analyzing only the texts swept in the meantime.
2. A sweep deletes the vectors and lexical texts that no remaining set
   references, one page of the primary key per transaction. Postings are deleted
   with their text.

Concurrency:

- A set is deleted under a share lock on its document row, after rechecking that
  it is still collectable. Ingestion updates that row to make a version current,
  so it waits; the pipeline then finds no set and rebuilds it.
- A sweep page holds `CONTENT_LOCK` exclusively. Every transaction that creates
  an embedding set or a lexical index set holds it shared (`share_content`) and
  stores again any vector or text it read earlier that a sweep removed. A sweep
  therefore never deletes a row that a committed set references.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Engine, text

PAGE_SIZE = 1000
CONTENT_LOCK = int.from_bytes(
    hashlib.sha256(b"ragforge:content-addressed-rows").digest()[:8], "big", signed=True
)


def _collectable(version: str, created: str) -> str:
    """SQL, never NULL: the set's version is not current, and nothing changed within retention.

    `d` is the set's document; `:retention` is in seconds.
    """

    return (
        f"((d.lifecycle_state <> 'active' OR d.current_version_id IS DISTINCT FROM {version}) "
        f"AND GREATEST(d.updated_at, {created}) < now() - make_interval(secs => :retention))"
    )


_EMBEDDING = _collectable("e.version_id", "e.created_at")
_LEXICAL = _collectable("s.version_id", "i.created_at")

# Each statement deletes the unreferenced rows among one page of the primary key and
# returns the page's last key (NULL past the end) and how many rows it deleted.
_SWEEP_VECTORS = """
WITH page AS (
    SELECT text_sha256 FROM embedding_vectors
    WHERE model_id = :model AND text_sha256 > CAST(:after AS bpchar)
    ORDER BY text_sha256 LIMIT :limit
), swept AS (
    DELETE FROM embedding_vectors v USING page p
    WHERE v.model_id = :model AND v.text_sha256 = p.text_sha256 AND NOT EXISTS (
        SELECT 1 FROM chunks c JOIN embedding_sets e ON e.chunk_set_id = c.chunk_set_id
        WHERE c.text_sha256 = v.text_sha256 AND e.model_id = v.model_id
    )
    RETURNING 1
)
SELECT (SELECT max(text_sha256) FROM page), (SELECT count(*) FROM swept)
"""
_SWEEP_TEXTS = """
WITH page AS (
    SELECT text_sha256 FROM lexical_texts
    WHERE analyzer = :analyzer AND text_sha256 > CAST(:after AS bpchar)
    ORDER BY text_sha256 LIMIT :limit
), swept AS (
    DELETE FROM lexical_texts t USING page p
    WHERE t.analyzer = :analyzer AND t.text_sha256 = p.text_sha256 AND NOT EXISTS (
        SELECT 1 FROM chunks c JOIN lexical_index_sets i ON i.chunk_set_id = c.chunk_set_id
        WHERE c.text_sha256 = t.text_sha256 AND i.analyzer = t.analyzer
    )
    RETURNING 1
)
SELECT (SELECT max(text_sha256) FROM page), (SELECT count(*) FROM swept)
"""


def share_content(connection: Connection) -> None:
    """Hold off sweeps until the transaction ends. Take it before writing a set."""

    connection.execute(text("SELECT pg_advisory_xact_lock_shared(:key)"), {"key": CONTENT_LOCK})


@dataclass(frozen=True)
class InactiveEmbeddingSet:
    embedding_set_id: UUID
    document_id: UUID
    model: str
    vector_count: int
    document_deleted: bool
    idle_since: datetime
    """The later of the document's last change and the set's creation."""


@dataclass(frozen=True)
class InactiveLexicalIndexSet:
    chunk_set_id: UUID
    analyzer: str
    document_id: UUID
    chunk_count: int
    document_deleted: bool
    idle_since: datetime


@dataclass(frozen=True)
class UnreferencedVectors:
    model_id: UUID
    model: str
    count: int


@dataclass(frozen=True)
class UnreferencedTexts:
    analyzer: str
    count: int


class GarbageCollector:
    def __init__(self, engine: Engine, retention_seconds: int, page_size: int = PAGE_SIZE) -> None:
        if retention_seconds < 0 or page_size < 1:
            raise ValueError("retention_seconds must be non-negative and page_size positive")
        self.engine = engine
        self.retention_seconds = retention_seconds
        self.page_size = page_size

    def _parameters(self, **extra: Any) -> dict[str, Any]:
        return {"retention": self.retention_seconds, **extra}

    # Inactive sets ----------------------------------------------------------------------

    def inactive_embedding_sets(self) -> list[InactiveEmbeddingSet]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT e.embedding_set_id, e.document_id, m.model, e.vector_count, "
                    "d.lifecycle_state <> 'active', GREATEST(d.updated_at, e.created_at) "
                    "FROM embedding_sets e JOIN embedding_models m ON m.model_id = e.model_id "
                    "JOIN documents d ON d.document_id = e.document_id "
                    f"WHERE {_EMBEDDING} ORDER BY e.document_id, e.embedding_set_id"
                ),
                self._parameters(),
            ).all()
        return [InactiveEmbeddingSet(*row) for row in rows]

    def inactive_lexical_index_sets(self) -> list[InactiveLexicalIndexSet]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT i.chunk_set_id, i.analyzer, s.document_id, i.chunk_count, "
                    "d.lifecycle_state <> 'active', GREATEST(d.updated_at, i.created_at) "
                    "FROM lexical_index_sets i "
                    "JOIN chunk_sets s ON s.chunk_set_id = i.chunk_set_id "
                    "JOIN documents d ON d.document_id = s.document_id "
                    f"WHERE {_LEXICAL} ORDER BY s.document_id, i.chunk_set_id, i.analyzer"
                ),
                self._parameters(),
            ).all()
        return [InactiveLexicalIndexSet(*row) for row in rows]

    def collect_embedding_set(self, embedding_set: UUID) -> bool:
        """Delete an embedding set that is still collectable, with its lineage edges.

        False when it is gone or no longer collectable. Its vectors stay until a
        sweep finds them unreferenced.
        """

        with self.engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT 1 FROM documents d "
                    "JOIN embedding_sets e ON e.document_id = d.document_id "
                    "WHERE e.embedding_set_id = :id FOR SHARE OF d"
                ),
                {"id": embedding_set},
            )
            row = connection.execute(
                text(
                    "DELETE FROM embedding_sets e USING documents d "
                    "WHERE e.embedding_set_id = :id AND d.document_id = e.document_id "
                    f"AND {_EMBEDDING} RETURNING e.chunk_set_id"
                ),
                self._parameters(id=embedding_set),
            ).first()
            if row is None:
                return False
            # Its edge from the chunk set, and the indexing edge that marks it as indexed.
            connection.execute(
                text(
                    "DELETE FROM lineage_edges WHERE (parent_type = 'chunk_set' "
                    "AND parent_id = :chunk_set AND child_type = 'embedding_set' "
                    "AND child_id = :id) OR (parent_type = 'embedding_set' AND parent_id = :id)"
                ),
                {"chunk_set": str(row.chunk_set_id), "id": str(embedding_set)},
            )
        return True

    def collect_lexical_index_set(self, chunk_set: UUID, analyzer: str) -> bool:
        """Delete a lexical index set that is still collectable. False otherwise."""

        with self.engine.begin() as connection:
            connection.execute(
                text(
                    "SELECT 1 FROM documents d JOIN chunk_sets s ON s.document_id = d.document_id "
                    "WHERE s.chunk_set_id = :id FOR SHARE OF d"
                ),
                {"id": chunk_set},
            )
            row = connection.execute(
                text(
                    "DELETE FROM lexical_index_sets i USING chunk_sets s, documents d "
                    "WHERE i.chunk_set_id = :id AND i.analyzer = :analyzer "
                    "AND s.chunk_set_id = i.chunk_set_id AND d.document_id = s.document_id "
                    f"AND {_LEXICAL} RETURNING i.chunk_set_id"
                ),
                self._parameters(id=chunk_set, analyzer=analyzer),
            ).first()
        return row is not None

    # Unreferenced rows ------------------------------------------------------------------

    def unreferenced_vectors(self) -> list[UnreferencedVectors]:
        """Vectors per model that no retained embedding set references.

        Collectable sets do not count, so before they are collected this is what
        collecting them and sweeping would delete.
        """

        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT v.model_id, m.model, count(*) FROM embedding_vectors v "
                    "JOIN embedding_models m ON m.model_id = v.model_id WHERE NOT EXISTS ("
                    "SELECT 1 FROM chunks c "
                    "JOIN embedding_sets e ON e.chunk_set_id = c.chunk_set_id "
                    "JOIN documents d ON d.document_id = e.document_id "
                    "WHERE c.text_sha256 = v.text_sha256 AND e.model_id = v.model_id "
                    f"AND NOT {_EMBEDDING}) "
                    "GROUP BY v.model_id, m.model ORDER BY m.model, v.model_id"
                ),
                self._parameters(),
            ).all()
        return [UnreferencedVectors(*row) for row in rows]

    def unreferenced_texts(self) -> list[UnreferencedTexts]:
        """Lexical texts per analyzer that no retained lexical index set references."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT t.analyzer, count(*) FROM lexical_texts t WHERE NOT EXISTS ("
                    "SELECT 1 FROM chunks c "
                    "JOIN lexical_index_sets i ON i.chunk_set_id = c.chunk_set_id "
                    "JOIN chunk_sets s ON s.chunk_set_id = i.chunk_set_id "
                    "JOIN documents d ON d.document_id = s.document_id "
                    "WHERE c.text_sha256 = t.text_sha256 AND i.analyzer = t.analyzer "
                    f"AND NOT {_LEXICAL}) GROUP BY t.analyzer ORDER BY t.analyzer"
                ),
                self._parameters(),
            ).all()
        return [UnreferencedTexts(*row) for row in rows]

    def sweep_vectors(self, model: UUID) -> int:
        """Delete the model's vectors that no embedding set references. Returns how many."""

        return self._sweep(_SWEEP_VECTORS, {"model": model})

    def sweep_texts(self, analyzer: str) -> int:
        """Delete the analyzer's texts, and their postings, that no lexical index set
        references. Returns how many texts."""

        return self._sweep(_SWEEP_TEXTS, {"analyzer": analyzer})

    def _sweep(self, statement: str, parameters: dict[str, Any]) -> int:
        swept, after = 0, ""
        while True:
            with self.engine.begin() as connection:
                connection.execute(
                    text("SELECT pg_advisory_xact_lock(:key)"), {"key": CONTENT_LOCK}
                )
                last, count = connection.execute(
                    text(statement), {**parameters, "after": after, "limit": self.page_size}
                ).one()
            if last is None:
                return swept
            swept += count
            after = last
