"""Embedding sets to the Qdrant retrieval index.

Qdrant is not a source of truth: indexing reads vectors and provenance from
PostgreSQL, verifies each vector's digest, and upserts deterministic points.
Indexing is idempotent and self-healing. When the collection already holds
every point of the chunk set, nothing is written; when points are missing
(a lost or rebuilt index), the whole set is upserted again.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from sqlalchemy import Engine, text

from ragforge.config import Settings
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import lineage_edge_id
from ragforge.embeddings import vectors
from ragforge.observability import observe_vector, record_points
from ragforge.processing.stage import Checkpoint, Outcome, announcement, run_stage, succeed
from ragforge.storage import qdrant
from ragforge.storage.database import make_engine
from ragforge.storage.runs import RunSubject

STAGE = "indexing"
TRANSFORMATION = f"{STAGE}:qdrant"
BATCH_SIZE = 256

_POINT_ROWS = (
    "SELECT c.chunk_id, c.chunk_index, c.chunk_set_id, c.document_id, c.version_id, "
    "s.normalization_id, c.start_offset, c.end_offset, c.token_count, c.text_sha256, "
    "d.source, d.source_uri, n.title, v.vector, v.vector_sha256 "
    "FROM embedding_sets e JOIN chunks c ON c.chunk_set_id = e.chunk_set_id "
    "JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id "
    "JOIN normalized_documents n ON n.normalization_id = s.normalization_id "
    "JOIN documents d ON d.document_id = c.document_id "
    "JOIN embedding_vectors v ON v.model_id = e.model_id AND v.text_sha256 = c.text_sha256 "
    "WHERE e.embedding_set_id = :id AND c.chunk_index > :after "
    "ORDER BY c.chunk_index LIMIT :limit"
)


class IndexingResult(BaseModel):
    embedding_set_id: UUID
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    model: str
    model_id: UUID
    collection: str
    point_count: int
    attempts: int


@dataclass(frozen=True)
class _Plan:
    embedding_set_id: UUID
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    model: str
    model_id: UUID
    dimension: int
    distance: str
    vector_count: int
    collection: str


def _collection_edge(plan: _Plan) -> UUID:
    return lineage_edge_id(
        "embedding_set",
        str(plan.embedding_set_id),
        "vector_collection",
        plan.collection,
        TRANSFORMATION,
    )


class IndexingService:
    def __init__(
        self,
        engine: Engine,
        client: QdrantClient,
        settings: Settings,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.client = client
        self.settings = settings
        self.sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "IndexingService":
        return cls(
            make_engine(settings),
            qdrant.make_client(settings),
            settings,
        )

    def index(
        self, embedding_set: UUID, force: bool = False, correlation_id: UUID | None = None
    ) -> IndexingResult:
        """Write the points of one embedding set to its model's collection.

        With `force`, points are upserted even when the collection already holds them.
        """

        plan = self._plan(embedding_set)
        execution = run_stage(
            self.engine,
            STAGE,
            lambda run, attempt, started: self._attempt(plan, force, run, attempt, started),
            max_attempts=self.settings.indexing_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("embedding_set", str(plan.embedding_set_id), plan.document_id),
            context={
                "document_id": str(plan.document_id),
                "embedding_set_id": str(plan.embedding_set_id),
                "collection": plan.collection,
            },
        )
        return IndexingResult(
            embedding_set_id=plan.embedding_set_id,
            chunk_set_id=plan.chunk_set_id,
            document_id=plan.document_id,
            version_id=plan.version_id,
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome=execution.outcome,
            model=plan.model,
            model_id=plan.model_id,
            collection=plan.collection,
            point_count=plan.vector_count,
            attempts=execution.attempts,
        )

    def checkpoint(self, embedding_set: UUID) -> Checkpoint:
        """Whether an embedding set was ever fully written to its collection.

        Reads PostgreSQL only: the lineage edge is recorded after every point is
        verified. Later drift in Qdrant is found and repaired by reconciliation.
        """

        plan = self._plan(embedding_set)
        with self.engine.connect() as connection:
            done = connection.scalar(
                text("SELECT 1 FROM lineage_edges WHERE edge_id = :id"),
                {"id": _collection_edge(plan)},
            )
        return Checkpoint(STAGE, embedding_set, embedding_set, None, "done" if done else "pending")

    def collection(self, model: str, model_id: UUID) -> str:
        return qdrant.collection_name(self.settings.qdrant_collection_prefix, model, model_id)

    def _plan(self, embedding_set: UUID) -> _Plan:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT e.embedding_set_id, e.chunk_set_id, e.document_id, e.version_id, "
                        "m.model, m.model_id, m.dimension, m.distance, e.vector_count, "
                        "d.lifecycle_state FROM embedding_sets e "
                        "JOIN embedding_models m ON m.model_id = e.model_id "
                        "JOIN documents d ON d.document_id = e.document_id "
                        "WHERE e.embedding_set_id = :id"
                    ),
                    {"id": embedding_set},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Embedding set", embedding_set)
        if row["lifecycle_state"] == "deleted":
            raise ConflictError("document is deleted; ingest it again to reactivate it")
        return _Plan(
            row["embedding_set_id"],
            row["chunk_set_id"],
            row["document_id"],
            row["version_id"],
            row["model"],
            row["model_id"],
            row["dimension"],
            row["distance"],
            row["vector_count"],
            self.collection(row["model"], row["model_id"]),
        )

    def _attempt(
        self, plan: _Plan, force: bool, run: UUID, attempt: UUID, started: float
    ) -> Outcome:
        qdrant.ensure_collection(self.client, plan.collection, plan.dimension, plan.distance)
        outcome: Outcome = "unchanged"
        written = 0
        if force or self._count(plan) != plan.vector_count:
            written = self._upsert(plan)
            if (indexed := self._count(plan)) != plan.vector_count:
                raise ArtifactIntegrityError(
                    f"collection {plan.collection} holds {indexed} of {plan.vector_count} points "
                    f"of chunk set {plan.chunk_set_id}"
                )
            outcome = "created"
        with self.engine.begin() as connection:
            recorded = connection.execute(
                text(
                    "INSERT INTO lineage_edges (edge_id, parent_type, parent_id, child_type, "
                    "child_id, transformation) VALUES (:id, 'embedding_set', :parent, "
                    "'vector_collection', :child, :transformation) ON CONFLICT DO NOTHING "
                    "RETURNING edge_id"
                ),
                {
                    "id": _collection_edge(plan),
                    "parent": str(plan.embedding_set_id),
                    "child": plan.collection,
                    "transformation": TRANSFORMATION,
                },
            ).first()
            succeed(
                connection,
                run,
                attempt,
                started,
                outcome,
                written * plan.dimension * 4,
                # An interrupted run may have written the points without recording the edge.
                announcement(
                    self.settings,
                    plan.version_id,
                    plan.embedding_set_id,
                    completes=recorded is not None,
                ),
            )
        if written:
            record_points(plan.model, written)
        return outcome

    def _count(self, plan: _Plan) -> int:
        return qdrant.count_chunk_set(self.client, plan.collection, plan.chunk_set_id)

    def _upsert(self, plan: _Plan) -> int:
        written, after = 0, -1
        while True:
            with self.engine.connect() as connection:
                rows = list(
                    connection.execute(
                        text(_POINT_ROWS),
                        {"id": plan.embedding_set_id, "after": after, "limit": BATCH_SIZE},
                    ).mappings()
                )
            if not rows:
                return written
            points = [self._point(plan, row) for row in rows]
            with observe_vector("upsert", plan.collection) as current:
                current.set_attribute("ragforge.points", len(points))
                self.client.upsert(plan.collection, points=points, wait=True)
            written += len(points)
            after = rows[-1]["chunk_index"]

    @staticmethod
    def _point(plan: _Plan, row: Any) -> models.PointStruct:
        data = bytes(row["vector"])
        if vectors.digest(data) != row["vector_sha256"]:
            raise ArtifactIntegrityError(
                f"stored vector of chunk {row['chunk_id']} does not match its SHA-256"
            )
        payload = {
            key: str(row[key]) if isinstance(row[key], UUID) else row[key]
            for key in (
                "chunk_id",
                "chunk_index",
                "chunk_set_id",
                "document_id",
                "version_id",
                "normalization_id",
                "start_offset",
                "end_offset",
                "token_count",
                "text_sha256",
                "source",
                "source_uri",
                "title",
            )
        }
        payload["model"] = plan.model
        payload["model_id"] = str(plan.model_id)
        return models.PointStruct(
            id=str(row["chunk_id"]), vector=vectors.unpack(data), payload=payload
        )
