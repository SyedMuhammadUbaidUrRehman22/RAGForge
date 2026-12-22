"""Trace a retrieval hit, or any chunk, back to the original bytes it came from.

    hit -> index -> embedding -> chunk -> Silver artifact -> Bronze bytes -> source

Every step names the version of what produced it: the retrieval configuration, the model
and its revision, the chunker and its sizes, and the parser. Chunks, versions, artifacts,
and configurations are never deleted, so a hit stays traceable after its document changed
or was deleted. Only its embedding set may have been garbage-collected (ADR-015); the model
is still known then.

A trace reads PostgreSQL. With `verify`, it also proves each step from the stored data: it
hashes the Bronze bytes, parses them again and compares the result with the Silver artifact,
cuts the chunk out of the artifact's text, and compares the vector and the indexed point.
"""

import hashlib
from collections.abc import Callable
from datetime import datetime
from functools import partial
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, JsonValue
from sqlalchemy import Connection, Engine, text

from ragforge.domain.contracts import LineageEdge, NormalizedDocument, SourceSpan
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import embedding_model_id
from ragforge.embeddings import vectors
from ragforge.observability import observe_vector
from ragforge.observability.tracing import span
from ragforge.orchestration.pipeline import Services
from ragforge.storage.objects import read_verified


class RetrievalStep(BaseModel):
    retrieval_run_id: UUID
    correlation_id: UUID
    query: str
    rank: int
    score: float
    retriever_ranks: dict[str, int]
    fingerprint: str
    configuration: dict[str, JsonValue]
    corpus_sha256: str
    created_at: datetime


class EmbeddingStep(BaseModel):
    model_id: UUID
    model: str
    provider: str
    model_name: str
    revision: str | None
    dimension: int
    model_fingerprint: str
    collection: str
    embedding_set_id: UUID | None = Field(
        default=None, description="None when the set was garbage-collected"
    )
    fingerprint: str | None = None
    run_id: UUID | None = None
    vector_sha256: str | None = None


class ChunkStep(BaseModel):
    chunk_id: UUID
    chunk_set_id: UUID
    chunk_index: int
    text: str
    text_sha256: str
    token_count: int
    start_offset: int
    end_offset: int
    chunker_version: str
    tokenizer_version: str
    chunk_size: int
    overlap: int
    fingerprint: str
    run_id: UUID


class SilverStep(BaseModel):
    normalization_id: UUID
    title: str
    parser_version: str
    schema_version: str
    fingerprint: str
    storage_uri: str
    artifact_sha256: str
    artifact_bytes: int
    run_id: UUID


class BronzeStep(BaseModel):
    version_id: UUID
    storage_uri: str
    content_sha256: str
    mime_type: str
    size_bytes: int | None
    ingested_at: datetime


class SourceStep(BaseModel):
    document_id: UUID
    source: str
    source_uri: str
    lifecycle_state: str
    is_current_version: bool = Field(description="Whether the hit's version is still the latest")


class LineageCheck(BaseModel):
    step: str
    ok: bool | None = Field(description="None when the step can no longer be checked")
    detail: str


class Lineage(BaseModel):
    retrieval: RetrievalStep | None = None
    embeddings: list[EmbeddingStep] = Field(
        description="For a hit, the model its query used, if any; for a chunk, every model"
    )
    chunk: ChunkStep
    silver: SilverStep
    bronze: BronzeStep
    source: SourceStep
    edges: list[LineageEdge] = Field(description="The recorded lineage edges between the steps")
    source_spans: list[SourceSpan] | None = Field(
        default=None, description="Verified traces only: source regions, such as PDF pages"
    )
    checks: list[LineageCheck] | None = None

    @property
    def verified(self) -> bool:
        """Every step was checked, and none contradicts the record."""

        return bool(self.checks) and all(check.ok is not False for check in self.checks or ())


_CHUNK = """
SELECT c.chunk_id, c.chunk_set_id, c.chunk_index, c.text, c.text_sha256, c.token_count,
    c.start_offset, c.end_offset, k.chunker_version, k.tokenizer_version, k.chunk_size, k.overlap,
    s.fingerprint AS chunking_fingerprint, s.run_id AS chunking_run, n.normalization_id, n.title,
    n.parser_version, n.schema_version, n.fingerprint AS normalization_fingerprint,
    n.storage_uri AS silver_uri, n.artifact_sha256, n.artifact_bytes, n.run_id AS silver_run,
    v.version_id, v.storage_uri AS bronze_uri, v.content_sha256, v.mime_type, v.size_bytes,
    v.created_at AS ingested_at, d.document_id, d.source, d.source_uri, d.lifecycle_state,
    d.current_version_id = v.version_id AS is_current_version
FROM chunks c
JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id
JOIN chunking_configurations k ON k.fingerprint = s.fingerprint
JOIN normalized_documents n ON n.normalization_id = s.normalization_id
JOIN document_versions v ON v.version_id = n.version_id
JOIN documents d ON d.document_id = v.document_id
WHERE c.chunk_id = :chunk
"""
_EMBEDDINGS = """
SELECT DISTINCT ON (m.model, m.model_id) m.model_id, m.model, m.provider, m.model_name,
    m.revision, m.dimension, m.fingerprint AS model_fingerprint, e.embedding_set_id,
    e.fingerprint, e.run_id, v.vector_sha256
FROM embedding_models m
LEFT JOIN embedding_sets e ON e.model_id = m.model_id AND e.chunk_set_id = :chunk_set
LEFT JOIN embedding_vectors v ON v.model_id = m.model_id AND v.text_sha256 = :text_sha
WHERE CASE WHEN CAST(:model AS uuid) IS NULL THEN e.embedding_set_id IS NOT NULL
    ELSE m.model_id = :model END
ORDER BY m.model, m.model_id, e.created_at
"""
_HIT = """
SELECT r.retrieval_run_id, r.correlation_id, r.query_text AS query, h.rank, h.score,
    h.retriever_ranks, r.fingerprint, c.configuration, r.corpus_sha256, r.created_at, h.chunk_id
FROM retrieval_runs r
JOIN retrieval_configurations c ON c.fingerprint = r.fingerprint
LEFT JOIN retrieval_hits h ON h.retrieval_run_id = r.retrieval_run_id AND h.rank = :rank
WHERE r.retrieval_run_id = :run
"""
_EDGES = """
SELECT edge_id, parent_type, parent_id, child_type, child_id, transformation, created_at
FROM lineage_edges
WHERE (parent_type = 'document_version' AND parent_id = :version
        AND child_type = 'normalized_document' AND child_id = :normalization)
    OR (parent_type = 'normalized_document' AND parent_id = :normalization
        AND child_type = 'chunk_set' AND child_id = :chunk_set)
    OR (parent_type = 'chunk_set' AND parent_id = :chunk_set
        AND child_type = 'embedding_set' AND child_id = ANY(:embedding_sets))
    OR (parent_type = 'embedding_set' AND parent_id = ANY(:embedding_sets)
        AND child_type = 'vector_collection' AND child_id = ANY(:collections))
"""
_ORDER = ("document_version", "normalized_document", "chunk_set", "embedding_set")


class LineageService:
    def __init__(self, services: Services) -> None:
        self.services = services

    @property
    def engine(self) -> Engine:
        return self.services.engine

    def trace_hit(self, retrieval_run: UUID, rank: int = 1, *, verify: bool = False) -> Lineage:
        """The path of one recorded hit. NotFoundError when the query had no such rank."""

        with span("lineage.trace", {"ragforge.verify": verify}), self.engine.connect() as open_:
            row = open_.execute(text(_HIT), {"run": retrieval_run, "rank": rank}).mappings().first()
            if row is None:
                raise NotFoundError("Retrieval run", retrieval_run)
            if row["chunk_id"] is None:
                raise NotFoundError(f"Hit {rank} of this retrieval run", retrieval_run)
            retrieval = RetrievalStep.model_validate(dict(row))
            model = retrieval.configuration.get("model_fingerprint")
            lineage = self._trace(
                open_, row["chunk_id"], embedding_model_id(str(model)) if model else None, not model
            )
            lineage.retrieval = retrieval
            return self._verified(open_, lineage) if verify else lineage

    def trace_chunk(self, chunk: UUID, *, verify: bool = False) -> Lineage:
        """The path of one chunk, with every model that embedded it."""

        with span("lineage.trace", {"ragforge.verify": verify}), self.engine.connect() as open_:
            lineage = self._trace(open_, chunk, None, False)
            return self._verified(open_, lineage) if verify else lineage

    def _trace(
        self, connection: Connection, chunk: UUID, model: UUID | None, without_model: bool
    ) -> Lineage:
        found = connection.execute(text(_CHUNK), {"chunk": chunk}).mappings().first()
        if found is None:
            raise NotFoundError("Chunk", chunk)
        row = dict(found)
        embeddings = []
        if not without_model:
            for item in connection.execute(
                text(_EMBEDDINGS),
                {
                    "chunk_set": row["chunk_set_id"],
                    "text_sha": row["text_sha256"],
                    "model": model,
                },
            ).mappings():
                collection = self.services.indexing.collection(item["model"], item["model_id"])
                embeddings.append(EmbeddingStep(**item, collection=collection))
        edges = [
            LineageEdge.model_validate(dict(edge))
            for edge in connection.execute(
                text(_EDGES),
                {
                    "version": str(row["version_id"]),
                    "normalization": str(row["normalization_id"]),
                    "chunk_set": str(row["chunk_set_id"]),
                    "embedding_sets": [
                        str(e.embedding_set_id) for e in embeddings if e.embedding_set_id
                    ],
                    "collections": [e.collection for e in embeddings],
                },
            ).mappings()
        ]
        edges.sort(key=lambda edge: (_ORDER.index(edge.parent_type), edge.parent_id))
        return Lineage(
            embeddings=embeddings,
            chunk=ChunkStep(
                **_only(ChunkStep, row),
                fingerprint=row["chunking_fingerprint"],
                run_id=row["chunking_run"],
            ),
            silver=SilverStep(
                **_only(SilverStep, row),
                fingerprint=row["normalization_fingerprint"],
                storage_uri=row["silver_uri"],
                run_id=row["silver_run"],
            ),
            bronze=BronzeStep(**_only(BronzeStep, row), storage_uri=row["bronze_uri"]),
            source=SourceStep(**_only(SourceStep, row)),
            edges=edges,
        )

    # Verification ---------------------------------------------------------------------------

    def _verified(self, connection: Connection, lineage: Lineage) -> Lineage:
        objects = self.services.ingestion.objects
        bronze, silver, chunk = lineage.bronze, lineage.silver, lineage.chunk
        artifact: list[NormalizedDocument] = []

        def bronze_bytes() -> str:
            data = read_verified(
                objects, bronze.storage_uri, bronze.content_sha256, bronze.size_bytes
            )
            return f"{len(data)} original bytes have the recorded SHA-256"

        def silver_artifact() -> str:
            data = read_verified(
                objects, silver.storage_uri, silver.artifact_sha256, silver.artifact_bytes
            )
            document = NormalizedDocument.model_validate_json(data)
            if (document.version_id, document.content_sha256) != (
                bronze.version_id,
                bronze.content_sha256,
            ):
                raise ArtifactIntegrityError("the artifact names other original bytes")
            artifact.append(document)
            return "the artifact has the recorded SHA-256 and names these original bytes"

        def parsing() -> str:
            record = next(
                item
                for item in self.services.normalization.normalizations(lineage.source.document_id)
                if item.normalization_id == silver.normalization_id
            )
            self.services.normalization.regenerate(record)
            return f"{silver.parser_version} parses the original bytes to this very artifact"

        def chunking() -> str:
            if not artifact:
                raise ConflictError("the Silver artifact could not be read")
            cut = artifact[0].text[chunk.start_offset : chunk.end_offset]
            digest = hashlib.sha256(chunk.text.encode()).hexdigest()
            if cut != chunk.text or digest != chunk.text_sha256:
                raise ArtifactIntegrityError("the chunk is not the slice its offsets name")
            return f"characters {chunk.start_offset} to {chunk.end_offset} of the artifact's text"

        def recorded_edges() -> str:
            sets = [e for e in lineage.embeddings if e.embedding_set_id is not None]
            present = {(edge.parent_type, edge.parent_id) for edge in lineage.edges}
            wanted = {
                ("document_version", str(bronze.version_id)),
                ("normalized_document", str(silver.normalization_id)),
            } | ({("chunk_set", str(chunk.chunk_set_id))} if sets else set())
            if missing := sorted(parent for parent, _ in wanted - present):
                raise ArtifactIntegrityError(f"no recorded edge leaves the {', '.join(missing)}")
            return f"{len(lineage.edges)} recorded edges connect the steps"

        checks = [
            _check("bronze", bronze_bytes),
            _check("silver", silver_artifact),
            _check("parsing", parsing),
            _check("chunking", chunking),
            _check("edges", recorded_edges),
        ]
        for step in lineage.embeddings:
            checks.append(
                _check(f"embedding:{step.model}", partial(self._vector, connection, step, chunk))
            )
        spans = None
        if artifact:
            spans = [
                item
                for item in artifact[0].source_spans
                if item.start_offset < chunk.end_offset and item.end_offset > chunk.start_offset
            ]
        return lineage.model_copy(update={"checks": checks, "source_spans": spans})

    def _vector(self, connection: Connection, step: EmbeddingStep, chunk: ChunkStep) -> str:
        if step.embedding_set_id is None or step.vector_sha256 is None:
            raise ConflictError("the embedding set was garbage-collected; its model is recorded")
        stored = connection.scalar(
            text(
                "SELECT vector FROM embedding_vectors "
                "WHERE model_id = :model AND text_sha256 = :sha"
            ),
            {"model": step.model_id, "sha": chunk.text_sha256},
        )
        if stored is None or vectors.digest(bytes(stored)) != step.vector_sha256:
            raise ArtifactIntegrityError("the stored vector does not have the recorded SHA-256")
        client = self.services.indexing.client
        with observe_vector("collection_exists", step.collection):
            exists = client.collection_exists(step.collection)
        points: list[Any] = []
        if exists:
            with observe_vector("retrieve", step.collection):
                points = client.retrieve(
                    step.collection, ids=[str(chunk.chunk_id)], with_payload=["text_sha256"]
                )
        if not points:
            raise ConflictError(
                "the vector is intact, but its point is not in the index: it was purged with a "
                "superseded version, or reconciliation has to restore it"
            )
        if (points[0].payload or {}).get("text_sha256") != chunk.text_sha256:
            raise ArtifactIntegrityError("the indexed point was made from another text")
        return "the stored vector has the recorded SHA-256, and its point names this text"


def _only(step: type[BaseModel], row: dict[str, Any]) -> dict[str, Any]:
    return {name: row[name] for name in step.model_fields if name in row}


def _check(step: str, prove: Callable[[], str]) -> LineageCheck:
    """Contradictions are findings; storage that does not answer is raised to the caller."""

    try:
        return LineageCheck(step=step, ok=True, detail=prove())
    except ConflictError as error:
        return LineageCheck(step=step, ok=None, detail=str(error))
    except ArtifactIntegrityError as error:
        return LineageCheck(step=step, ok=False, detail=str(error))
