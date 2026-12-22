"""Bronze-to-Silver normalization: validation, quarantine, lineage, and bounded retries."""

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from typing import Literal
from uuid import UUID

import orjson
import structlog
from minio import Minio
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import NormalizationRecord, NormalizedDocument, QuarantineRecord
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import lineage_edge_id, normalization_id, quarantine_id
from ragforge.observability import record_quarantine
from ragforge.processing.normalization import (
    Candidate,
    Provenance,
    Rejection,
    normalization_fingerprint,
    normalize_document,
    serialize_artifact,
)
from ragforge.processing.parsers import Parser, ParserInfo, ParserRegistry, default_registry
from ragforge.processing.stage import (
    Checkpoint,
    Outcome,
    announcement,
    checkpoint_state,
    run_stage,
    succeed,
)
from ragforge.processing.validation import DEFAULT_RULES, RuleSet
from ragforge.storage.database import make_engine
from ragforge.storage.objects import (
    make_client,
    object_matches,
    object_uri,
    put_immutable,
    read_verified,
    restore_object,
)
from ragforge.storage.runs import RunSubject

STAGE = "normalization"
logger = structlog.get_logger()


class NormalizationResult(BaseModel):
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    parser_version: str
    fingerprint: str
    normalization_id: UUID | None = None
    quarantine_id: UUID | None = None
    attempts: int


@dataclass(frozen=True)
class _Target:
    provenance: Provenance
    storage_uri: str
    size_bytes: int | None  # None only for versions recorded before migration 0002
    lifecycle_state: str


@dataclass(frozen=True)
class _Plan:
    target: _Target
    parser: Parser
    fingerprint: str
    normalization_id: UUID
    quarantine_id: UUID


def _json(value: object) -> str:
    return orjson.dumps(value).decode()


class NormalizationService:
    def __init__(
        self,
        engine: Engine,
        objects: Minio,
        settings: Settings,
        registry: ParserRegistry | None = None,
        rules: RuleSet[Candidate] = DEFAULT_RULES,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.objects = objects
        self.settings = settings
        self.registry = registry or default_registry()
        self.rules = rules
        self.sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "NormalizationService":
        return cls(
            make_engine(settings),
            make_client(settings),
            settings,
        )

    def parsers(self) -> list[ParserInfo]:
        return self.registry.describe()

    def normalize(
        self,
        document: UUID,
        version: UUID | None = None,
        parser: str | None = None,
        correlation_id: UUID | None = None,
    ) -> NormalizationResult:
        """Normalize one version (the current one by default) with a selectable parser.

        Request errors (unknown records, deleted documents, unknown or incompatible
        parsers) are raised before a run is recorded. Every attempt is durable.
        """

        plan = self._plan(document, version, parser)
        p = plan.target.provenance
        execution = run_stage(
            self.engine,
            STAGE,
            lambda run, attempt, started: self._attempt(plan, run, attempt, started),
            max_attempts=self.settings.normalization_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("version", str(p.version_id), p.document_id),
            context={
                "document_id": str(p.document_id),
                "version_id": str(p.version_id),
                "parser": plan.parser.parser_version,
            },
        )
        outcome = execution.outcome
        return NormalizationResult(
            document_id=p.document_id,
            version_id=p.version_id,
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome=outcome,
            parser_version=plan.parser.parser_version,
            fingerprint=plan.fingerprint,
            normalization_id=plan.normalization_id if outcome != "quarantined" else None,
            quarantine_id=plan.quarantine_id if outcome == "quarantined" else None,
            attempts=execution.attempts,
        )

    def checkpoint(
        self, document: UUID, version: UUID | None = None, parser: str | None = None
    ) -> Checkpoint:
        """Whether a version already has its normalization (or quarantine) under a parser.

        Reads metadata only. Raises like `normalize` for unknown or deleted documents.
        """

        plan = self._plan(document, version, parser)
        state = checkpoint_state(self._prior_outcome(plan))
        return Checkpoint(
            STAGE,
            plan.target.provenance.version_id,
            plan.normalization_id,
            plan.quarantine_id if state == "quarantined" else None,
            state,
        )

    def _plan(self, document: UUID, version: UUID | None, selector: str | None) -> _Plan:
        target = self._target(document, version)
        if target.lifecycle_state == "deleted":
            raise ConflictError("document is deleted; ingest it again to reactivate it")
        parser = self.registry.resolve(target.provenance.mime_type, selector)
        fingerprint = normalization_fingerprint(parser, self.rules)
        version_id = target.provenance.version_id
        return _Plan(
            target,
            parser,
            fingerprint,
            normalization_id(version_id, fingerprint),
            quarantine_id(version_id, STAGE, fingerprint),
        )

    def _target(self, document: UUID, version: UUID | None) -> _Target:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT d.document_id, d.source, d.source_uri, d.lifecycle_state, "
                        "d.current_version_id, v.version_id, v.content_sha256, v.storage_uri, "
                        "v.mime_type, v.size_bytes FROM documents d LEFT JOIN document_versions v "
                        "ON v.document_id = d.document_id "
                        "AND v.version_id = COALESCE(CAST(:version AS uuid), d.current_version_id) "
                        "WHERE d.document_id = :document"
                    ),
                    {"document": document, "version": version},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Document", document)
        if row["version_id"] is None:
            raise NotFoundError("Version", version or row["current_version_id"])
        return _Target(
            Provenance(
                document_id=row["document_id"],
                version_id=row["version_id"],
                source=row["source"],
                source_uri=row["source_uri"],
                mime_type=row["mime_type"],
                content_sha256=row["content_sha256"],
            ),
            row["storage_uri"],
            row["size_bytes"],
            row["lifecycle_state"],
        )

    def _attempt(self, plan: _Plan, run: UUID, attempt: UUID, started: float) -> Outcome:
        if prior := self._prior_outcome(plan):
            with self.engine.begin() as connection:
                succeed(connection, run, attempt, started, prior, byte_count=0)
            return prior
        target = plan.target
        announce = announcement(
            self.settings, target.provenance.version_id, plan.normalization_id, plan.quarantine_id
        )
        data = read_verified(
            self.objects, target.storage_uri, target.provenance.content_sha256, target.size_bytes
        )
        result = normalize_document(data, target.provenance, plan.parser, self.rules)
        if isinstance(result, Rejection):
            with self.engine.begin() as connection:
                inserted = self._quarantine(connection, plan, run, result)
                succeed(connection, run, attempt, started, "quarantined", len(data), announce)
            if inserted:
                record_quarantine(STAGE, [violation.rule for violation in result.violations])
            logger.warning(
                "document_quarantined", rules=[violation.rule for violation in result.violations]
            )
            return "quarantined"
        artifact = serialize_artifact(result)
        outcome: Outcome = "unchanged"
        with self.engine.begin() as connection:
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": int.from_bytes(plan.normalization_id.bytes[:8], signed=True)},
            )
            if not self._exists(connection, plan.normalization_id):
                self._store(connection, plan, run, result, artifact)
                outcome = "created"
            succeed(connection, run, attempt, started, outcome, len(data), announce)
        return outcome

    def _prior_outcome(self, plan: _Plan) -> Outcome | None:
        """Identical input and configuration: reuse the earlier decision without reading."""

        with self.engine.connect() as connection:
            if self._exists(connection, plan.normalization_id):
                return "unchanged"
            if connection.scalar(
                text("SELECT 1 FROM quarantine_records WHERE quarantine_id=:id"),
                {"id": plan.quarantine_id},
            ):
                return "quarantined"
        return None

    @staticmethod
    def _exists(connection: Connection, normalization: UUID) -> bool:
        return bool(
            connection.scalar(
                text("SELECT 1 FROM normalized_documents WHERE normalization_id=:id"),
                {"id": normalization},
            )
        )

    def _store(
        self,
        connection: Connection,
        plan: _Plan,
        run: UUID,
        document: NormalizedDocument,
        artifact: bytes,
    ) -> None:
        sha = hashlib.sha256(artifact).hexdigest()
        key = (
            f"silver/{document.document_id}/{document.version_id}/{document.normalization_id}.json"
        )
        # The artifact is deterministic, so an orphan from a failed commit matches and is reused.
        put_immutable(
            self.objects,
            self.settings.silver_bucket,
            key,
            BytesIO(artifact),
            len(artifact),
            sha,
            "application/json",
        )
        connection.execute(
            text(
                "INSERT INTO normalized_documents (normalization_id, document_id, version_id, "
                "run_id, parser_version, schema_version, fingerprint, title, language, metadata, "
                "warnings, char_count, text_sha256, storage_uri, artifact_sha256, artifact_bytes) "
                "VALUES (:id, :document, :version, :run, :parser, :schema, :fingerprint, :title, "
                ":language, CAST(:metadata AS jsonb), CAST(:warnings AS jsonb), :chars, :text_sha, "
                ":uri, :artifact_sha, :artifact_bytes)"
            ),
            {
                "id": document.normalization_id,
                "document": document.document_id,
                "version": document.version_id,
                "run": run,
                "parser": document.parser_version,
                "schema": document.schema_version,
                "fingerprint": document.fingerprint,
                "title": document.title,
                "language": document.language,
                "metadata": _json(document.metadata),
                "warnings": _json(document.warnings),
                "chars": len(document.text),
                "text_sha": document.text_sha256,
                "uri": object_uri(self.settings.silver_bucket, key),
                "artifact_sha": sha,
                "artifact_bytes": len(artifact),
            },
        )
        transformation = f"{STAGE}:{plan.parser.parser_version}"
        parent, child = str(document.version_id), str(document.normalization_id)
        connection.execute(
            text(
                "INSERT INTO lineage_edges (edge_id, parent_type, parent_id, child_type, child_id, "
                "transformation) VALUES (:id, 'document_version', :parent, "
                "'normalized_document', :child, :transformation) ON CONFLICT DO NOTHING"
            ),
            {
                "id": lineage_edge_id(
                    "document_version", parent, "normalized_document", child, transformation
                ),
                "parent": parent,
                "child": child,
                "transformation": transformation,
            },
        )

    @staticmethod
    def _quarantine(connection: Connection, plan: _Plan, run: UUID, rejection: Rejection) -> bool:
        p = plan.target.provenance
        row = connection.execute(
            text(
                "INSERT INTO quarantine_records (quarantine_id, run_id, document_id, version_id, "
                "stage, fingerprint, reason, violations) VALUES (:id, :run, :document, :version, "
                ":stage, :fingerprint, :reason, CAST(:violations AS jsonb)) "
                "ON CONFLICT (quarantine_id) DO NOTHING RETURNING quarantine_id"
            ),
            {
                "id": plan.quarantine_id,
                "run": run,
                "document": p.document_id,
                "version": p.version_id,
                "stage": STAGE,
                "fingerprint": rejection.fingerprint,
                "reason": rejection.reason,
                "violations": _json([v.model_dump(mode="json") for v in rejection.violations]),
            },
        ).first()
        return row is not None

    def restore_artifact(self, normalization: UUID) -> bool:
        """Rewrite a missing or damaged Silver artifact from Bronze; False when it is intact.

        Possible only while the recorded parser and rules still produce the recorded
        fingerprint, and only when the regenerated bytes equal the recorded SHA-256:
        the artifact is a pure function of its input and configuration.
        """

        record = self._record(normalization)
        if object_matches(
            self.objects, record.storage_uri, record.artifact_bytes, record.artifact_sha256
        ):
            return False
        artifact = self.regenerate(record)
        return restore_object(
            self.objects,
            record.storage_uri,
            BytesIO(artifact),
            len(artifact),
            record.artifact_sha256,
            "application/json",
        )

    def regenerate(self, record: NormalizationRecord) -> bytes:
        """Parse the original Bronze bytes again and prove they yield the recorded artifact.

        ConflictError when the parser or rules that made it are gone, ArtifactIntegrityError
        when the bytes or the result differ from what was recorded.
        """

        target = self._target(record.document_id, record.version_id)
        parser = self.registry.resolve(target.provenance.mime_type, record.parser_version)
        if normalization_fingerprint(parser, self.rules) != record.fingerprint:
            raise ConflictError(
                f"normalization {record.normalization_id} was made under a configuration this "
                "service no longer has; normalize the version again instead"
            )
        data = read_verified(
            self.objects, target.storage_uri, target.provenance.content_sha256, target.size_bytes
        )
        result = normalize_document(data, target.provenance, parser, self.rules)
        artifact = b"" if isinstance(result, Rejection) else serialize_artifact(result)
        if hashlib.sha256(artifact).hexdigest() != record.artifact_sha256:
            raise ArtifactIntegrityError(
                f"regenerated artifact of normalization {record.normalization_id} does not match "
                "its record"
            )
        return artifact

    def get_normalized(self, normalization: UUID) -> NormalizedDocument:
        record = self._record(normalization)
        data = read_verified(
            self.objects, record.storage_uri, record.artifact_sha256, record.artifact_bytes
        )
        return NormalizedDocument.model_validate_json(data)

    def _record(self, normalization: UUID) -> NormalizationRecord:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text("SELECT * FROM normalized_documents WHERE normalization_id=:id"),
                    {"id": normalization},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Normalization", normalization)
        return NormalizationRecord.model_validate(dict(row))

    def normalizations(self, document: UUID) -> list[NormalizationRecord]:
        return [
            NormalizationRecord.model_validate(row)
            for row in self._document_rows(document, "normalized_documents")
        ]

    def quarantine(self, document: UUID) -> list[QuarantineRecord]:
        return [
            QuarantineRecord.model_validate(row)
            for row in self._document_rows(document, "quarantine_records")
        ]

    def _document_rows(
        self, document: UUID, table: Literal["normalized_documents", "quarantine_records"]
    ) -> list[dict[str, object]]:
        with self.engine.connect() as connection:
            if not connection.scalar(
                text("SELECT 1 FROM documents WHERE document_id=:id"), {"id": document}
            ):
                raise NotFoundError("Document", document)
            rows = connection.execute(
                text(f"SELECT * FROM {table} WHERE document_id=:id ORDER BY created_at, 1"),
                {"id": document},
            ).mappings()
            return [dict(row) for row in rows]
