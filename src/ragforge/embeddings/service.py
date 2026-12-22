"""Gold chunk sets to embedding sets: registry, incremental generation, validation, quarantine.

Vectors are content-addressed by `(model_id, chunk text SHA-256)`. Embedding a
chunk set reuses every vector already stored for the same model and text, from
any chunk set, document, or version, and generates only the missing ones.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import orjson
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import (
    Chunk,
    ChunkEmbedding,
    EmbeddingModelRecord,
    EmbeddingSetRecord,
    Violation,
)
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import (
    configuration_fingerprint,
    embedding_set_id,
    lineage_edge_id,
    quarantine_id,
)
from ragforge.embeddings import vectors
from ragforge.embeddings.embedding_sets import (
    embedding_configuration,
    model_fingerprint,
    model_identity,
    vectors_digest,
)
from ragforge.embeddings.models import EmbedderInfo, EmbedderRegistry, EmbeddingModel
from ragforge.embeddings.models import default_registry as default_embedders
from ragforge.embeddings.serving import resolve_model
from ragforge.embeddings.validation import (
    DEFAULT_INPUT_RULES,
    DEFAULT_VECTOR_RULES,
    EmbeddingCandidate,
    EmbeddingInput,
)
from ragforge.observability import observe_model, record_embeddings, record_quarantine
from ragforge.processing.chunking import chunks_digest
from ragforge.processing.chunking.service import CHUNK_COLUMNS
from ragforge.processing.normalization import Rejection
from ragforge.processing.stage import (
    Announcement,
    Checkpoint,
    Outcome,
    announcement,
    checkpoint_state,
    run_stage,
    succeed,
)
from ragforge.processing.validation import RuleSet
from ragforge.storage.database import make_engine
from ragforge.storage.garbage import share_content
from ragforge.storage.runs import RunSubject

STAGE = "embedding"
MAX_PAGE = 1000

_EMBEDDING_SET_COLUMNS = (
    "e.embedding_set_id, e.chunk_set_id, e.document_id, e.version_id, e.run_id, e.fingerprint, "
    "e.model_id, m.model, m.dimension, e.vector_count, e.unique_text_count, e.new_vector_count, "
    "e.vectors_sha256, e.created_at FROM embedding_sets e "
    "JOIN embedding_models m ON m.model_id = e.model_id"
)
_VECTOR_COLUMNS = (
    "c.chunk_id, c.chunk_index, c.text_sha256, v.model_id, v.vector, v.vector_sha256 "
    "FROM embedding_sets e JOIN chunks c ON c.chunk_set_id = e.chunk_set_id "
    "JOIN embedding_vectors v ON v.model_id = e.model_id AND v.text_sha256 = c.text_sha256"
)


class EmbeddingResult(BaseModel):
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    model: str
    model_id: UUID
    dimension: int
    fingerprint: str
    embedding_set_id: UUID | None = None
    quarantine_id: UUID | None = None
    vector_count: int | None = None
    new_vector_count: int | None = None
    attempts: int


@dataclass(frozen=True)
class _Source:
    chunk_set_id: UUID
    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    chunk_count: int
    chunks_sha256: str


@dataclass(frozen=True)
class _Plan:
    source: _Source
    model: EmbeddingModel
    model_id: UUID
    model_fingerprint: str
    configuration: dict[str, Any]
    fingerprint: str
    embedding_set_id: UUID
    quarantine_id: UUID


@dataclass(frozen=True)
class _Vector:
    data: bytes
    sha256: str
    norm: float


def _json(value: object) -> str:
    return orjson.dumps(value).decode()


def _advisory_key(identifier: UUID) -> int:
    return int.from_bytes(identifier.bytes[:8], signed=True)


def _stored(data: bytes, sha256: str, model: UUID, text_sha256: str) -> _Vector:
    if vectors.digest(data) != sha256:
        raise ArtifactIntegrityError(
            f"stored vector of text {text_sha256} under model {model} does not match its SHA-256"
        )
    return _Vector(data, sha256, vectors.norm(vectors.unpack(data)))


def register_model(connection: Connection, model: EmbeddingModel) -> UUID:
    """Enter a model in the registry of used models, unless it is there. Returns its ID."""

    model_id = model_identity(model)
    connection.execute(
        text(
            "INSERT INTO embedding_models (model_id, model, provider, model_name, revision, "
            "dimension, distance, normalized, max_input_tokens, fingerprint, configuration) "
            "VALUES (:id, :model, :provider, :name, :revision, :dimension, :distance, "
            ":normalized, :max_tokens, :fingerprint, CAST(:configuration AS jsonb)) "
            "ON CONFLICT (model_id) DO NOTHING"
        ),
        {
            "id": model_id,
            "model": model.model,
            "provider": model.provider,
            "name": model.model_name,
            "revision": model.revision,
            "dimension": model.dimension,
            "distance": model.distance,
            "normalized": model.normalized,
            "max_tokens": model.max_input_tokens,
            "fingerprint": model_fingerprint(model),
            "configuration": _json(model.configuration()),
        },
    )
    return model_id


class EmbeddingService:
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        registry: EmbedderRegistry | None = None,
        input_rules: RuleSet[EmbeddingInput] = DEFAULT_INPUT_RULES,
        vector_rules: RuleSet[EmbeddingCandidate] = DEFAULT_VECTOR_RULES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.registry = registry or default_embedders(settings)
        self.input_rules = input_rules
        self.vector_rules = vector_rules
        self.sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "EmbeddingService":
        return cls(make_engine(settings), settings)

    def embedders(self) -> list[EmbedderInfo]:
        """Every selectable model. The default is the one that serves."""

        return self.registry.describe(self.resolve(None).model)

    def resolve(self, selector: str | None) -> EmbeddingModel:
        """The selected model, or the serving model without a selector."""

        return resolve_model(self.engine, self.registry, selector)

    def fingerprint(self, model: EmbeddingModel) -> str:
        """The fingerprint of the embedding sets this service writes for a model."""

        return configuration_fingerprint(
            embedding_configuration(model, self.input_rules, self.vector_rules)
        )

    def embed(
        self,
        chunk_set: UUID,
        model: str | None = None,
        correlation_id: UUID | None = None,
    ) -> EmbeddingResult:
        """Embed every chunk of a chunk set with a selectable model, or quarantine the set.

        Request errors (unknown chunk sets or models, deleted documents) are raised
        before a run is recorded. An identical request does no new work.
        """

        plan = self._plan(chunk_set, model)
        source = plan.source
        execution = run_stage(
            self.engine,
            STAGE,
            lambda run, attempt, started: self._attempt(plan, run, attempt, started),
            max_attempts=self.settings.embedding_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("chunk_set", str(source.chunk_set_id), source.document_id),
            context={
                "document_id": str(source.document_id),
                "version_id": str(source.version_id),
                "chunk_set_id": str(source.chunk_set_id),
                "model": plan.model.model,
            },
        )
        quarantined = execution.outcome == "quarantined"
        record = None if quarantined else self.embedding_set(plan.embedding_set_id)
        return EmbeddingResult(
            chunk_set_id=source.chunk_set_id,
            document_id=source.document_id,
            version_id=source.version_id,
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome=execution.outcome,
            model=plan.model.model,
            model_id=plan.model_id,
            dimension=plan.model.dimension,
            fingerprint=plan.fingerprint,
            embedding_set_id=None if record is None else record.embedding_set_id,
            quarantine_id=plan.quarantine_id if quarantined else None,
            vector_count=None if record is None else record.vector_count,
            new_vector_count=None if record is None else record.new_vector_count,
            attempts=execution.attempts,
        )

    def checkpoint(self, chunk_set: UUID, model: str | None = None) -> Checkpoint:
        """Whether a chunk set already has its embedding set (or quarantine) under a model.

        Reads metadata only; raises like `embed` for invalid requests.
        """

        plan = self._plan(chunk_set, model)
        state = checkpoint_state(self._prior_outcome(plan))
        return Checkpoint(
            STAGE,
            chunk_set,
            plan.embedding_set_id,
            plan.quarantine_id if state == "quarantined" else None,
            state,
        )

    def _plan(self, chunk_set: UUID, selector: str | None) -> _Plan:
        source = self._source(chunk_set)
        model = self.resolve(selector)
        configuration = embedding_configuration(model, self.input_rules, self.vector_rules)
        fingerprint = configuration_fingerprint(configuration)
        model_print = model_fingerprint(model)
        return _Plan(
            source,
            model,
            model_identity(model),
            model_print,
            configuration,
            fingerprint,
            embedding_set_id(chunk_set, fingerprint),
            quarantine_id(chunk_set, STAGE, fingerprint),
        )

    def _source(self, chunk_set: UUID) -> _Source:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT s.chunk_set_id, s.normalization_id, s.document_id, s.version_id, "
                        "s.chunk_count, s.chunks_sha256, d.lifecycle_state FROM chunk_sets s "
                        "JOIN documents d USING (document_id) WHERE s.chunk_set_id = :id"
                    ),
                    {"id": chunk_set},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Chunk set", chunk_set)
        if row["lifecycle_state"] == "deleted":
            raise ConflictError("document is deleted; ingest it again to reactivate it")
        return _Source(
            row["chunk_set_id"],
            row["normalization_id"],
            row["document_id"],
            row["version_id"],
            row["chunk_count"],
            row["chunks_sha256"],
        )

    def _attempt(self, plan: _Plan, run: UUID, attempt: UUID, started: float) -> Outcome:
        if prior := self._prior_outcome(plan):
            with self.engine.begin() as connection:
                succeed(connection, run, attempt, started, prior, byte_count=0)
            return prior
        chunks = self._read_chunks(plan.source)
        byte_count = sum(len(chunk.text.encode()) for chunk in chunks)
        if violations := self.input_rules.check(EmbeddingInput(plan.model, chunks)):
            return self._reject(plan, run, attempt, started, violations, byte_count)

        cached = self._cached(plan, {chunk.text_sha256 for chunk in chunks})
        missing: dict[str, str] = {}
        for chunk in chunks:
            if chunk.text_sha256 not in cached:
                missing.setdefault(chunk.text_sha256, chunk.text)
        generated = self._generate(plan.model, list(missing.values()))
        fresh = dict(zip(missing, generated, strict=True))
        candidate = EmbeddingCandidate(
            plan.model,
            chunks,
            tuple(
                tuple(fresh[c.text_sha256])
                if c.text_sha256 in fresh
                else tuple(vectors.unpack(cached[c.text_sha256].data))
                for c in chunks
            ),
        )
        if violations := self.vector_rules.check(candidate):
            return self._reject(plan, run, attempt, started, violations, byte_count)

        new_vectors = {sha: self._encode(vector) for sha, vector in fresh.items()}
        outcome: Outcome = "unchanged"
        inserted = 0
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _advisory_key(plan.embedding_set_id)},
            )
            share_content(connection)
            self._register(connection, plan)
            if not self._exists(connection, plan.embedding_set_id):
                inserted = self._insert_vectors(connection, plan, run, new_vectors)
                stored = self._stored_digests(connection, plan, chunks)
                restored = 0
                if swept := {sha: cached[sha] for sha in cached.keys() - stored.keys()}:
                    # Garbage collection removed these after they were read: store them again.
                    restored = self._insert_vectors(connection, plan, run, swept)
                    stored = self._stored_digests(connection, plan, chunks)
                self._store(connection, plan, run, chunks, inserted + restored, stored)
                outcome = "created"
            succeed(connection, run, attempt, started, outcome, byte_count, self._announce(plan))
        if outcome == "created":
            record_embeddings(plan.model.model, inserted, len(chunks) - inserted)
        return outcome

    def _announce(self, plan: _Plan) -> Announcement | None:
        return announcement(
            self.settings, plan.source.version_id, plan.embedding_set_id, plan.quarantine_id
        )

    def _reject(
        self,
        plan: _Plan,
        run: UUID,
        attempt: UUID,
        started: float,
        violations: Sequence[Violation],
        byte_count: int,
    ) -> Outcome:
        rejection = Rejection(tuple(violations), plan.fingerprint)
        with self.engine.begin() as connection:
            self._register(connection, plan)
            inserted = self._quarantine(connection, plan, run, rejection)
            succeed(
                connection, run, attempt, started, "quarantined", byte_count, self._announce(plan)
            )
        if inserted:
            record_quarantine(STAGE, [violation.rule for violation in rejection.violations])
        return "quarantined"

    def _generate(self, model: EmbeddingModel, texts: list[str]) -> list[list[float]]:
        size = self.settings.embedding_batch_size
        generated: list[list[float]] = []
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            with observe_model(model.model, "embed_documents", len(batch)):
                generated.extend(model.embed_documents(batch))
        if len(generated) != len(texts):
            # A model defect, not a data-quality problem: the run fails.
            raise RuntimeError(f"{model.model} returned {len(generated)} vectors for {len(texts)}")
        return generated

    @staticmethod
    def _encode(vector: Sequence[float]) -> _Vector:
        data = vectors.pack(vector)
        return _Vector(data, vectors.digest(data), vectors.norm(vectors.unpack(data)))

    def _read_chunks(self, source: _Source) -> tuple[Chunk, ...]:
        """Read the chunk set in order and prove it still matches its recorded digest."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text(f"SELECT {CHUNK_COLUMNS} WHERE c.chunk_set_id = :id ORDER BY c.chunk_index"),
                {"id": source.chunk_set_id},
            ).mappings()
            chunks = tuple(Chunk.model_validate(dict(row)) for row in rows)
        if len(chunks) != source.chunk_count or chunks_digest(chunks) != source.chunks_sha256:
            raise ArtifactIntegrityError(
                f"chunks of chunk set {source.chunk_set_id} do not match its recorded digest"
            )
        return chunks

    def _cached(self, plan: _Plan, digests: set[str]) -> dict[str, _Vector]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT text_sha256, vector, vector_sha256 FROM embedding_vectors "
                    "WHERE model_id = :model AND text_sha256 = ANY(CAST(:digests AS text[]))"
                ),
                {"model": plan.model_id, "digests": sorted(digests)},
            )
            return {
                row.text_sha256: _stored(
                    bytes(row.vector), row.vector_sha256, plan.model_id, row.text_sha256
                )
                for row in rows
            }

    def _prior_outcome(self, plan: _Plan) -> Outcome | None:
        """Identical input and configuration: reuse the earlier decision without reading."""

        with self.engine.connect() as connection:
            if self._exists(connection, plan.embedding_set_id):
                return "unchanged"
            if connection.scalar(
                text("SELECT 1 FROM quarantine_records WHERE quarantine_id=:id"),
                {"id": plan.quarantine_id},
            ):
                return "quarantined"
        return None

    @staticmethod
    def _exists(connection: Connection, embedding_set: UUID) -> bool:
        return bool(
            connection.scalar(
                text("SELECT 1 FROM embedding_sets WHERE embedding_set_id=:id"),
                {"id": embedding_set},
            )
        )

    @staticmethod
    def _register(connection: Connection, plan: _Plan) -> None:
        register_model(connection, plan.model)
        connection.execute(
            text(
                "INSERT INTO embedding_configurations (fingerprint, model_id, configuration) "
                "VALUES (:fingerprint, :model, CAST(:configuration AS jsonb)) "
                "ON CONFLICT (fingerprint) DO NOTHING"
            ),
            {
                "fingerprint": plan.fingerprint,
                "model": plan.model_id,
                "configuration": _json(plan.configuration),
            },
        )

    @staticmethod
    def _insert_vectors(
        connection: Connection, plan: _Plan, run: UUID, new: dict[str, _Vector]
    ) -> int:
        """Insert generated vectors and return how many rows were added.

        A vector a concurrent writer stored first for the same key is kept.
        """

        if not new:
            return 0
        digests = sorted(new)
        rows = connection.execute(
            text(
                "INSERT INTO embedding_vectors (model_id, text_sha256, dimension, vector, "
                "vector_sha256, norm, run_id) SELECT :model, t.sha, :dimension, t.vector, "
                "t.vector_sha, t.norm, :run FROM unnest(CAST(:digests AS text[]), "
                "CAST(:vectors AS bytea[]), CAST(:vector_digests AS text[]), "
                "CAST(:norms AS float8[])) AS t(sha, vector, vector_sha, norm) "
                "ON CONFLICT (model_id, text_sha256) DO NOTHING RETURNING text_sha256"
            ),
            {
                "model": plan.model_id,
                "dimension": plan.model.dimension,
                "run": run,
                "digests": digests,
                "vectors": [new[sha].data for sha in digests],
                "vector_digests": [new[sha].sha256 for sha in digests],
                "norms": [new[sha].norm for sha in digests],
            },
        )
        return len(rows.all())

    @staticmethod
    def _stored_digests(
        connection: Connection, plan: _Plan, chunks: tuple[Chunk, ...]
    ) -> dict[str, str]:
        """The vector SHA-256 stored for each chunk text that has a vector under the model."""

        rows = connection.execute(
            text(
                "SELECT text_sha256, vector_sha256 FROM embedding_vectors "
                "WHERE model_id = :model AND text_sha256 = ANY(CAST(:digests AS text[]))"
            ),
            {"model": plan.model_id, "digests": sorted({chunk.text_sha256 for chunk in chunks})},
        )
        return {row.text_sha256: row.vector_sha256 for row in rows}

    @staticmethod
    def _store(
        connection: Connection,
        plan: _Plan,
        run: UUID,
        chunks: tuple[Chunk, ...],
        new_vector_count: int,
        stored: dict[str, str],
    ) -> None:
        source = plan.source
        digests = sorted({chunk.text_sha256 for chunk in chunks})
        # The digest covers the vectors as stored, whichever writer stored them.
        if len(stored) != len(digests):
            raise ArtifactIntegrityError(
                f"vectors of chunk set {source.chunk_set_id} are missing after insertion"
            )
        connection.execute(
            text(
                "INSERT INTO embedding_sets (embedding_set_id, chunk_set_id, document_id, "
                "version_id, fingerprint, model_id, run_id, vector_count, unique_text_count, "
                "new_vector_count, vectors_sha256) VALUES (:id, :chunk_set, :document, :version, "
                ":fingerprint, :model, :run, :count, :unique, :new, :sha)"
            ),
            {
                "id": plan.embedding_set_id,
                "chunk_set": source.chunk_set_id,
                "document": source.document_id,
                "version": source.version_id,
                "fingerprint": plan.fingerprint,
                "model": plan.model_id,
                "run": run,
                "count": len(chunks),
                "unique": len(digests),
                "new": new_vector_count,
                "sha": vectors_digest([(c.chunk_id, stored[c.text_sha256]) for c in chunks]),
            },
        )
        transformation = f"{STAGE}:{plan.model.model}"
        parent, child = str(source.chunk_set_id), str(plan.embedding_set_id)
        connection.execute(
            text(
                "INSERT INTO lineage_edges (edge_id, parent_type, parent_id, child_type, child_id, "
                "transformation) VALUES (:id, 'chunk_set', :parent, 'embedding_set', :child, "
                ":transformation) ON CONFLICT DO NOTHING"
            ),
            {
                "id": lineage_edge_id("chunk_set", parent, "embedding_set", child, transformation),
                "parent": parent,
                "child": child,
                "transformation": transformation,
            },
        )

    @staticmethod
    def _quarantine(connection: Connection, plan: _Plan, run: UUID, rejection: Rejection) -> bool:
        source = plan.source
        row = connection.execute(
            text(
                "INSERT INTO quarantine_records (quarantine_id, run_id, document_id, version_id, "
                "normalization_id, chunk_set_id, stage, fingerprint, reason, violations) VALUES "
                "(:id, :run, :document, :version, :normalization, :chunk_set, :stage, "
                ":fingerprint, :reason, CAST(:violations AS jsonb)) "
                "ON CONFLICT (quarantine_id) DO NOTHING RETURNING quarantine_id"
            ),
            {
                "id": plan.quarantine_id,
                "run": run,
                "document": source.document_id,
                "version": source.version_id,
                "normalization": source.normalization_id,
                "chunk_set": source.chunk_set_id,
                "stage": STAGE,
                "fingerprint": rejection.fingerprint,
                "reason": rejection.reason,
                "violations": _json([v.model_dump(mode="json") for v in rejection.violations]),
            },
        ).first()
        return row is not None

    def embedding_set(self, embedding_set: UUID) -> EmbeddingSetRecord:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(f"SELECT {_EMBEDDING_SET_COLUMNS} WHERE e.embedding_set_id = :id"),
                    {"id": embedding_set},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Embedding set", embedding_set)
        return EmbeddingSetRecord.model_validate(dict(row))

    def embedding_sets(self, chunk_set: UUID) -> list[EmbeddingSetRecord]:
        with self.engine.connect() as connection:
            if not connection.scalar(
                text("SELECT 1 FROM chunk_sets WHERE chunk_set_id=:id"), {"id": chunk_set}
            ):
                raise NotFoundError("Chunk set", chunk_set)
            rows = connection.execute(
                text(
                    f"SELECT {_EMBEDDING_SET_COLUMNS} WHERE e.chunk_set_id = :id "
                    "ORDER BY e.created_at, e.embedding_set_id"
                ),
                {"id": chunk_set},
            ).mappings()
            return [EmbeddingSetRecord.model_validate(dict(row)) for row in rows]

    def vectors(
        self, embedding_set: UUID, offset: int = 0, limit: int = 100
    ) -> list[ChunkEmbedding]:
        """Vectors of one set in chunk order, each verified against its digest."""

        if offset < 0 or not 0 < limit <= MAX_PAGE:
            raise ValueError(f"offset must be non-negative and limit between 1 and {MAX_PAGE}")
        with self.engine.connect() as connection:
            if not self._exists(connection, embedding_set):
                raise NotFoundError("Embedding set", embedding_set)
            rows = connection.execute(
                text(
                    f"SELECT {_VECTOR_COLUMNS} WHERE e.embedding_set_id = :id "
                    "ORDER BY c.chunk_index LIMIT :limit OFFSET :offset"
                ),
                {"id": embedding_set, "limit": limit, "offset": offset},
            ).mappings()
            result = []
            for row in rows:
                data = bytes(row["vector"])
                _stored(data, row["vector_sha256"], row["model_id"], row["text_sha256"])
                result.append(
                    ChunkEmbedding.model_validate({**row, "vector": vectors.unpack(data)})
                )
            return result

    def models(self) -> list[EmbeddingModelRecord]:
        """The registry of every embedding model configuration that has been used."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text("SELECT * FROM embedding_models ORDER BY created_at, model_id")
            ).mappings()
            return [EmbeddingModelRecord.model_validate(dict(row)) for row in rows]
