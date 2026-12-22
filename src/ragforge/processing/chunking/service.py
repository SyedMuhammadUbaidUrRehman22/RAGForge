"""Silver-to-Gold chunking: validation, quarantine, lineage, and bounded retries."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import orjson
from minio import Minio
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import (
    Chunk,
    ChunkingConfiguration,
    ChunkSetRecord,
    NormalizedDocument,
)
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import (
    chunk_set_id,
    configuration_fingerprint,
    lineage_edge_id,
    quarantine_id,
)
from ragforge.observability import record_chunks, record_quarantine
from ragforge.processing.chunking.chunk_sets import (
    ChunkSet,
    ChunkSetCandidate,
    chunk_document,
    chunking_configuration,
)
from ragforge.processing.chunking.chunkers import (
    Chunker,
    ChunkerInfo,
    ChunkerRegistry,
    ChunkingParameters,
    default_registry,
)
from ragforge.processing.chunking.tokenizers import DEFAULT_TOKENIZER, Tokenizer
from ragforge.processing.chunking.validation import DEFAULT_CHUNK_RULES
from ragforge.processing.normalization import Rejection
from ragforge.processing.stage import (
    Checkpoint,
    Outcome,
    announcement,
    checkpoint_state,
    run_stage,
    succeed,
)
from ragforge.processing.validation import RuleSet
from ragforge.storage.database import make_engine
from ragforge.storage.objects import make_client, read_verified
from ragforge.storage.runs import RunSubject

STAGE = "chunking"
MAX_PAGE = 1000

CHUNK_COLUMNS = (
    "c.chunk_id, c.chunk_set_id, s.normalization_id, c.document_id, c.version_id, "
    "c.chunk_index, c.text, c.text_sha256, c.token_count, c.start_offset, c.end_offset, "
    "s.fingerprint FROM chunks c JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id"
)
_CHUNK_SET_COLUMNS = (
    "s.chunk_set_id, s.normalization_id, s.document_id, s.version_id, s.run_id, s.fingerprint, "
    "g.chunker_version, g.tokenizer_version, g.chunk_size, g.overlap, s.chunk_count, "
    "s.token_count, s.chunks_sha256, s.created_at FROM chunk_sets s "
    "JOIN chunking_configurations g ON g.fingerprint = s.fingerprint"
)


class ChunkingResult(BaseModel):
    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    chunker_version: str
    chunk_size: int
    overlap: int
    fingerprint: str
    chunk_set_id: UUID | None = None
    quarantine_id: UUID | None = None
    chunk_count: int | None = None
    attempts: int


@dataclass(frozen=True)
class _Source:
    """The Silver artifact a chunking run reads."""

    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    storage_uri: str
    artifact_sha256: str
    artifact_bytes: int
    text_sha256: str


@dataclass(frozen=True)
class _Plan:
    source: _Source
    chunker: Chunker
    parameters: ChunkingParameters
    configuration: dict[str, Any]
    fingerprint: str
    chunk_set_id: UUID
    quarantine_id: UUID


def _json(value: object) -> str:
    return orjson.dumps(value).decode()


def _advisory_key(identifier: UUID) -> int:
    return int.from_bytes(identifier.bytes[:8], signed=True)


class ChunkingService:
    def __init__(
        self,
        engine: Engine,
        objects: Minio,
        settings: Settings,
        registry: ChunkerRegistry | None = None,
        tokenizer: Tokenizer = DEFAULT_TOKENIZER,
        rules: RuleSet[ChunkSetCandidate] = DEFAULT_CHUNK_RULES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.objects = objects
        self.settings = settings
        self.registry = registry or default_registry()
        self.tokenizer = tokenizer
        self.rules = rules
        self.sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "ChunkingService":
        return cls(
            make_engine(settings),
            make_client(settings),
            settings,
        )

    def chunkers(self) -> list[ChunkerInfo]:
        return self.registry.describe()

    def chunk(
        self,
        normalization: UUID,
        chunker: str | None = None,
        chunk_size: int | None = None,
        overlap: int | None = None,
        correlation_id: UUID | None = None,
    ) -> ChunkingResult:
        """Chunk one Silver artifact with a selectable chunker and parameters.

        Request errors (unknown normalizations, deleted documents, unknown chunkers,
        invalid parameters) are raised before a run is recorded. Every attempt is
        durable; an identical request does no new work.
        """

        plan = self._plan(normalization, chunker, chunk_size, overlap)
        source = plan.source
        execution = run_stage(
            self.engine,
            STAGE,
            lambda run, attempt, started: self._attempt(plan, run, attempt, started),
            max_attempts=self.settings.chunking_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("normalization", str(source.normalization_id), source.document_id),
            context={
                "document_id": str(source.document_id),
                "version_id": str(source.version_id),
                "normalization_id": str(source.normalization_id),
                "chunker": plan.chunker.chunker_version,
            },
        )
        quarantined = execution.outcome == "quarantined"
        return ChunkingResult(
            normalization_id=source.normalization_id,
            document_id=source.document_id,
            version_id=source.version_id,
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome=execution.outcome,
            chunker_version=plan.chunker.chunker_version,
            chunk_size=plan.parameters.chunk_size,
            overlap=plan.parameters.overlap,
            fingerprint=plan.fingerprint,
            chunk_set_id=None if quarantined else plan.chunk_set_id,
            quarantine_id=plan.quarantine_id if quarantined else None,
            chunk_count=None if quarantined else self.chunk_set(plan.chunk_set_id).chunk_count,
            attempts=execution.attempts,
        )

    def checkpoint(
        self,
        normalization: UUID,
        chunker: str | None = None,
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> Checkpoint:
        """Whether a Silver artifact already has its chunk set (or quarantine) under a
        configuration. Reads metadata only; raises like `chunk` for invalid requests."""

        plan = self._plan(normalization, chunker, chunk_size, overlap)
        state = checkpoint_state(self._prior_outcome(plan))
        return Checkpoint(
            STAGE,
            normalization,
            plan.chunk_set_id,
            plan.quarantine_id if state == "quarantined" else None,
            state,
        )

    def _plan(
        self,
        normalization: UUID,
        selector: str | None,
        chunk_size: int | None,
        overlap: int | None,
    ) -> _Plan:
        source = self._source(normalization)
        chunker = self.registry.resolve(selector)
        parameters = ChunkingParameters.with_defaults(chunk_size, overlap)
        configuration = chunking_configuration(chunker, self.tokenizer, parameters, self.rules)
        fingerprint = configuration_fingerprint(configuration)
        return _Plan(
            source,
            chunker,
            parameters,
            configuration,
            fingerprint,
            chunk_set_id(normalization, fingerprint),
            quarantine_id(normalization, STAGE, fingerprint),
        )

    def _source(self, normalization: UUID) -> _Source:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT n.normalization_id, n.document_id, n.version_id, n.storage_uri, "
                        "n.artifact_sha256, n.artifact_bytes, n.text_sha256, d.lifecycle_state "
                        "FROM normalized_documents n JOIN documents d USING (document_id) "
                        "WHERE n.normalization_id = :id"
                    ),
                    {"id": normalization},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Normalization", normalization)
        if row["lifecycle_state"] == "deleted":
            raise ConflictError("document is deleted; ingest it again to reactivate it")
        return _Source(
            row["normalization_id"],
            row["document_id"],
            row["version_id"],
            row["storage_uri"],
            row["artifact_sha256"],
            row["artifact_bytes"],
            row["text_sha256"],
        )

    def _attempt(self, plan: _Plan, run: UUID, attempt: UUID, started: float) -> Outcome:
        if prior := self._prior_outcome(plan):
            with self.engine.begin() as connection:
                succeed(connection, run, attempt, started, prior, byte_count=0)
            return prior
        announce = announcement(
            self.settings, plan.source.version_id, plan.chunk_set_id, plan.quarantine_id
        )
        document = self._read_input(plan.source)
        result = chunk_document(document, plan.chunker, self.tokenizer, plan.parameters, self.rules)
        if isinstance(result, Rejection):
            with self.engine.begin() as connection:
                self._register_configuration(connection, plan)
                inserted = self._quarantine(connection, plan, run, result)
                succeed(
                    connection,
                    run,
                    attempt,
                    started,
                    "quarantined",
                    plan.source.artifact_bytes,
                    announce,
                )
            if inserted:
                record_quarantine(STAGE, [violation.rule for violation in result.violations])
            return "quarantined"
        outcome: Outcome = "unchanged"
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _advisory_key(plan.chunk_set_id)},
            )
            self._register_configuration(connection, plan)
            if not self._exists(connection, plan.chunk_set_id):
                self._store(connection, plan, run, result)
                outcome = "created"
            succeed(
                connection, run, attempt, started, outcome, plan.source.artifact_bytes, announce
            )
        if outcome == "created":
            record_chunks(plan.chunker.chunker_version, len(result.chunks))
        return outcome

    def _read_input(self, source: _Source) -> NormalizedDocument:
        data = read_verified(
            self.objects, source.storage_uri, source.artifact_sha256, source.artifact_bytes
        )
        document = NormalizedDocument.model_validate_json(data)
        if (
            document.normalization_id != source.normalization_id
            or document.text_sha256 != source.text_sha256
        ):
            raise ArtifactIntegrityError(
                f"stored artifact {source.storage_uri} does not match its normalization record"
            )
        return document

    def _prior_outcome(self, plan: _Plan) -> Outcome | None:
        """Identical input and configuration: reuse the earlier decision without reading."""

        with self.engine.connect() as connection:
            if self._exists(connection, plan.chunk_set_id):
                return "unchanged"
            if connection.scalar(
                text("SELECT 1 FROM quarantine_records WHERE quarantine_id=:id"),
                {"id": plan.quarantine_id},
            ):
                return "quarantined"
        return None

    @staticmethod
    def _exists(connection: Connection, chunk_set: UUID) -> bool:
        return bool(
            connection.scalar(
                text("SELECT 1 FROM chunk_sets WHERE chunk_set_id=:id"), {"id": chunk_set}
            )
        )

    @staticmethod
    def _register_configuration(connection: Connection, plan: _Plan) -> None:
        connection.execute(
            text(
                "INSERT INTO chunking_configurations (fingerprint, chunker_version, "
                "tokenizer_version, chunk_size, overlap, configuration) VALUES (:fingerprint, "
                ":chunker, :tokenizer, :size, :overlap, CAST(:configuration AS jsonb)) "
                "ON CONFLICT (fingerprint) DO NOTHING"
            ),
            {
                "fingerprint": plan.fingerprint,
                "chunker": plan.configuration["chunker"],
                "tokenizer": plan.configuration["tokenizer"],
                "size": plan.parameters.chunk_size,
                "overlap": plan.parameters.overlap,
                "configuration": _json(plan.configuration),
            },
        )

    @staticmethod
    def _store(connection: Connection, plan: _Plan, run: UUID, chunk_set: ChunkSet) -> None:
        source = plan.source
        connection.execute(
            text(
                "INSERT INTO chunk_sets (chunk_set_id, normalization_id, document_id, version_id, "
                "fingerprint, run_id, chunk_count, token_count, chunks_sha256) VALUES (:id, "
                ":normalization, :document, :version, :fingerprint, :run, :count, :tokens, :sha)"
            ),
            {
                "id": chunk_set.chunk_set_id,
                "normalization": source.normalization_id,
                "document": source.document_id,
                "version": source.version_id,
                "fingerprint": chunk_set.fingerprint,
                "run": run,
                "count": len(chunk_set.chunks),
                "tokens": chunk_set.token_count,
                "sha": chunk_set.chunks_sha256,
            },
        )
        connection.execute(
            text(
                "INSERT INTO chunks (chunk_id, chunk_set_id, document_id, version_id, chunk_index, "
                "text, text_sha256, token_count, start_offset, end_offset) VALUES (:chunk_id, "
                ":chunk_set_id, :document_id, :version_id, :chunk_index, :text, :text_sha256, "
                ":token_count, :start_offset, :end_offset)"
            ),
            [
                chunk.model_dump(exclude={"normalization_id", "fingerprint"})
                for chunk in chunk_set.chunks
            ],
        )
        transformation = f"{STAGE}:{chunk_set.chunker_version}"
        parent, child = str(source.normalization_id), str(chunk_set.chunk_set_id)
        connection.execute(
            text(
                "INSERT INTO lineage_edges (edge_id, parent_type, parent_id, child_type, child_id, "
                "transformation) VALUES (:id, 'normalized_document', :parent, 'chunk_set', "
                ":child, :transformation) ON CONFLICT DO NOTHING"
            ),
            {
                "id": lineage_edge_id(
                    "normalized_document", parent, "chunk_set", child, transformation
                ),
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
                "normalization_id, stage, fingerprint, reason, violations) VALUES (:id, :run, "
                ":document, :version, :normalization, :stage, :fingerprint, :reason, "
                "CAST(:violations AS jsonb)) ON CONFLICT (quarantine_id) DO NOTHING "
                "RETURNING quarantine_id"
            ),
            {
                "id": plan.quarantine_id,
                "run": run,
                "document": source.document_id,
                "version": source.version_id,
                "normalization": source.normalization_id,
                "stage": STAGE,
                "fingerprint": rejection.fingerprint,
                "reason": rejection.reason,
                "violations": _json([v.model_dump(mode="json") for v in rejection.violations]),
            },
        ).first()
        return row is not None

    def chunk_set(self, chunk_set: UUID) -> ChunkSetRecord:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(f"SELECT {_CHUNK_SET_COLUMNS} WHERE s.chunk_set_id = :id"),
                    {"id": chunk_set},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Chunk set", chunk_set)
        return ChunkSetRecord.model_validate(dict(row))

    def chunk_sets(self, normalization: UUID) -> list[ChunkSetRecord]:
        with self.engine.connect() as connection:
            if not connection.scalar(
                text("SELECT 1 FROM normalized_documents WHERE normalization_id=:id"),
                {"id": normalization},
            ):
                raise NotFoundError("Normalization", normalization)
            rows = connection.execute(
                text(
                    f"SELECT {_CHUNK_SET_COLUMNS} WHERE s.normalization_id = :id "
                    "ORDER BY s.created_at, s.chunk_set_id"
                ),
                {"id": normalization},
            ).mappings()
            return [ChunkSetRecord.model_validate(dict(row)) for row in rows]

    def chunks(self, chunk_set: UUID, offset: int = 0, limit: int = 100) -> list[Chunk]:
        """Chunks of one set in order; `limit` is capped at MAX_PAGE."""

        if offset < 0 or not 0 < limit <= MAX_PAGE:
            raise ValueError(f"offset must be non-negative and limit between 1 and {MAX_PAGE}")
        with self.engine.connect() as connection:
            if not self._exists(connection, chunk_set):
                raise NotFoundError("Chunk set", chunk_set)
            rows = connection.execute(
                text(
                    f"SELECT {CHUNK_COLUMNS} WHERE c.chunk_set_id = :id "
                    "ORDER BY c.chunk_index LIMIT :limit OFFSET :offset"
                ),
                {"id": chunk_set, "limit": limit, "offset": offset},
            ).mappings()
            return [Chunk.model_validate(dict(row)) for row in rows]

    def get_chunk(self, chunk: UUID) -> Chunk:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(f"SELECT {CHUNK_COLUMNS} WHERE c.chunk_id = :id"), {"id": chunk}
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Chunk", chunk)
        return Chunk.model_validate(dict(row))

    def configurations(self) -> list[ChunkingConfiguration]:
        """The registry of every chunking configuration that has been used."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text("SELECT * FROM chunking_configurations ORDER BY created_at, fingerprint")
            ).mappings()
            return [ChunkingConfiguration.model_validate(dict(row)) for row in rows]
