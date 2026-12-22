"""Synchronous ingestion into immutable Bronze objects and transactional metadata."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from typing import BinaryIO, Literal, cast
from urllib.parse import quote, urlparse
from urllib.request import url2pathname
from uuid import UUID, uuid4

import structlog
from minio import Minio
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, text
from structlog.contextvars import bound_contextvars

from ragforge.config import Settings
from ragforge.domain.contracts import Document, DocumentVersion
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.domain.events import DocumentDeletedV1, DocumentIngestedV1, EventType
from ragforge.domain.identity import document_id, version_id
from ragforge.events.outbox import emit
from ragforge.observability import record_stage
from ragforge.observability.tracing import correlation_scope, current_correlation, span
from ragforge.storage import runs
from ragforge.storage.database import make_engine
from ragforge.storage.objects import (
    make_client,
    object_matches,
    object_uri,
    put_immutable,
    restore_object,
)

STAGE = "ingestion"
MIME_TYPES = {
    ".md": "text/markdown",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
}
logger = structlog.get_logger()


class IngestionResult(BaseModel):
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Literal["created", "unchanged"]
    size_bytes: int


def canonical_file(path: Path) -> Path:
    """Resolve aliases and Windows case before deriving identity."""
    return Path(os.path.normcase(str(path.resolve(strict=True))))


def local_source(source_uri: str) -> Path | None:
    """The local path a filesystem source URI names; None for any other URI."""

    parsed = urlparse(source_uri)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return None
    return Path(url2pathname(parsed.path))


def readable_source(source: str, source_uri: str) -> Path | None:
    """The file a filesystem document was ingested from, if it is still readable here."""

    path = local_source(source_uri) if source == "filesystem" else None
    if path is None or not path.is_file():
        return None
    return path if canonical_file(path).as_uri() == source_uri else None


def upload_uri(filename: str) -> str:
    """An upload names a source; it never asks the server to read a local path."""
    if not filename or filename in {".", ".."} or any(c in filename for c in ("/", "\\", "\x00")):
        raise ValueError("upload filename must be a single filename")
    return "upload://local/" + quote(filename, safe="")


class IngestionService:
    def __init__(self, engine: Engine, objects: Minio, settings: Settings) -> None:
        self.engine = engine
        self.objects = objects
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> "IngestionService":
        return cls(
            make_engine(settings),
            make_client(settings),
            settings,
        )

    def ingest_file(self, path: Path, correlation_id: UUID | None = None) -> IngestionResult:
        path = canonical_file(path)
        if not path.is_file():
            raise ValueError("source must be a regular file")
        with path.open("rb") as stream:
            return self.ingest(stream, "filesystem", path.as_uri(), path.name, correlation_id)

    def ingest(
        self,
        stream: BinaryIO,
        source: Literal["filesystem", "upload"],
        source_uri: str,
        filename: str,
        correlation_id: UUID | None = None,
    ) -> IngestionResult:
        run, attempt = uuid4(), uuid4()
        correlation = correlation_id or current_correlation() or uuid4()
        document = document_id(source, source_uri)
        with (
            correlation_scope(correlation),
            span(
                f"stage.{STAGE}",
                {
                    "ragforge.stage": STAGE,
                    "ragforge.run_id": str(run),
                    "ragforge.input_type": "source",
                    "ragforge.input_id": source_uri,
                    "ragforge.document_id": str(document),
                },
            ) as stage_span,
            span(
                "stage.attempt", {"ragforge.attempt_number": 1, "ragforge.attempt_id": str(attempt)}
            ),
        ):
            try:
                result = self._ingest(
                    stream, source, source_uri, filename, run, attempt, correlation, document
                )
            except Exception:
                stage_span.set_attributes({"ragforge.outcome": "failed", "ragforge.attempts": 1})
                raise
            stage_span.set_attributes({"ragforge.outcome": result.outcome, "ragforge.attempts": 1})
            return result

    def _ingest(
        self,
        stream: BinaryIO,
        source: Literal["filesystem", "upload"],
        source_uri: str,
        filename: str,
        run: UUID,
        attempt: UUID,
        correlation: UUID,
        document: UUID,
    ) -> IngestionResult:
        started = perf_counter()
        size = 0
        with self.engine.begin() as connection:
            runs.start_run(
                connection,
                run,
                correlation,
                STAGE,
                runs.RunSubject("source", source_uri, document),
            )
            runs.start_attempt(connection, attempt, run, STAGE, 1)
        with bound_contextvars(run_id=str(run), correlation_id=str(correlation)):
            try:
                mime = MIME_TYPES.get(Path(filename).suffix.lower())
                if mime is None:
                    raise ValueError("supported extensions: .md, .html, .htm, .pdf, .txt")
                # Snapshot once so uploaded bytes match the digest even if the source changes.
                with TemporaryFile() as snapshot:
                    digest = hashlib.sha256()
                    while block := stream.read(1024 * 1024):
                        size += len(block)
                        if size > self.settings.max_document_bytes:
                            raise ValueError("document exceeds configured size limit")
                        digest.update(block)
                        snapshot.write(block)
                    sha = digest.hexdigest()
                    version = version_id(document, sha)
                    key = f"bronze/{document}/{sha}"
                    with self.engine.begin() as connection:
                        self._lock(connection, document)
                        existing = connection.execute(
                            text("SELECT version_id FROM document_versions WHERE version_id=:id"),
                            {"id": version},
                        ).first()
                        outcome: Literal["created", "unchanged"] = (
                            "unchanged" if existing else "created"
                        )
                        if not existing:
                            snapshot.seek(0)
                            self._upload(key, cast(BinaryIO, snapshot), size, sha, mime)
                            connection.execute(
                                text(
                                    "INSERT INTO documents (document_id, source, source_uri) "
                                    "VALUES (:id, :source, :uri) "
                                    "ON CONFLICT (document_id) DO NOTHING"
                                ),
                                {"id": document, "source": source, "uri": source_uri},
                            )
                            connection.execute(
                                text(
                                    "INSERT INTO document_versions "
                                    "(version_id, document_id, content_sha256, storage_uri, "
                                    "mime_type, size_bytes) VALUES (:version, :document, :sha, "
                                    ":uri, :mime, :size)"
                                ),
                                {
                                    "version": version,
                                    "document": document,
                                    "sha": sha,
                                    "uri": object_uri(self.settings.bronze_bucket, key),
                                    "mime": mime,
                                    "size": size,
                                },
                            )
                        # Holding the document lock, so no other ingest or delete intervenes.
                        changed = connection.scalar(
                            text(
                                "SELECT current_version_id IS DISTINCT FROM :version "
                                "OR lifecycle_state <> 'active' FROM documents "
                                "WHERE document_id=:id"
                            ),
                            {"version": version, "id": document},
                        )
                        connection.execute(
                            text(
                                "UPDATE documents SET current_version_id=:version, "
                                "lifecycle_state='active', updated_at=now() WHERE document_id=:id"
                            ),
                            {"version": version, "id": document},
                        )
                        self._finish(
                            connection, run, attempt, size, perf_counter() - started, outcome
                        )
                        if changed and self.settings.events_enabled:
                            emit(
                                connection,
                                EventType.DOCUMENT_INGESTED,
                                DocumentIngestedV1(
                                    version_id=version,
                                    content_sha256=sha,
                                    mime_type=mime,
                                    source=source,
                                    source_uri=source_uri,
                                ),
                                source_id=run,
                                document_id=document,
                                correlation_id=correlation,
                            )
                result = IngestionResult(
                    document_id=document,
                    version_id=version,
                    run_id=run,
                    correlation_id=correlation,
                    outcome=outcome,
                    size_bytes=size,
                )
            except Exception as error:
                try:
                    with self.engine.begin() as connection:
                        self._finish(
                            connection,
                            run,
                            attempt,
                            size,
                            perf_counter() - started,
                            "failed",
                            error,
                        )
                except Exception:
                    # The durable running row remains visible if the database is unavailable.
                    logger.error(
                        "ingestion_failure_record_unavailable", error_type=type(error).__name__
                    )
                record_stage("ingestion", "failed", perf_counter() - started)
                logger.error("ingestion_failed", error_type=type(error).__name__, byte_count=size)
                raise
            record_stage("ingestion", outcome, perf_counter() - started)
            logger.info(
                "ingestion_finished",
                outcome=outcome,
                byte_count=size,
                document_id=str(document),
                version_id=str(version),
            )
            return result

    @staticmethod
    def _lock(connection: Connection, document: UUID) -> None:
        # ponytail: hold one document lock during upload; stage uploads if lock time becomes costly.
        connection.execute(
            text("SELECT pg_advisory_xact_lock(:key)"),
            {"key": int.from_bytes(document.bytes[:8], signed=True)},
        )

    def _upload(self, key: str, stream: BinaryIO, size: int, sha: str, mime: str) -> None:
        # A matching orphan from a previous failed metadata transaction is reused.
        put_immutable(self.objects, self.settings.bronze_bucket, key, stream, size, sha, mime)

    @staticmethod
    def _finish(
        connection: Connection,
        run: UUID,
        attempt: UUID,
        size: int,
        duration: float,
        outcome: str,
        error: Exception | None = None,
    ) -> None:
        runs.finish_attempt(
            connection,
            attempt,
            outcome=outcome,
            duration_seconds=duration,
            byte_count=size,
            error=error,
            # Do not persist database URLs, credentials, or source bytes in error text.
            error_message="Ingestion failed; inspect service logs.",
        )
        runs.finish_run(connection, run, "failed" if error else "succeeded")

    def get_document(self, document: UUID) -> Document:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text("SELECT * FROM documents WHERE document_id=:id"), {"id": document}
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Document", document)
        return Document.model_validate(dict(row))

    def versions(self, document: UUID) -> list[DocumentVersion]:
        self.get_document(document)
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT * FROM document_versions WHERE document_id=:id "
                    "ORDER BY created_at, version_id"
                ),
                {"id": document},
            ).mappings()
            return [DocumentVersion.model_validate(dict(row)) for row in rows]

    def delete_document(self, document: UUID) -> Document:
        with self.engine.begin() as connection:
            self._lock(connection, document)
            was_active = connection.scalar(
                text("SELECT lifecycle_state = 'active' FROM documents WHERE document_id=:id"),
                {"id": document},
            )
            row = (
                connection.execute(
                    text(
                        "UPDATE documents SET lifecycle_state='deleted', updated_at=now() "
                        "WHERE document_id=:id RETURNING *"
                    ),
                    {"id": document},
                )
                .mappings()
                .first()
            )
            if row is None:
                raise NotFoundError("Document", document)
            if was_active and self.settings.events_enabled:
                emit(
                    connection,
                    EventType.DOCUMENT_DELETED,
                    DocumentDeletedV1(version_id=row["current_version_id"]),
                    source_id=uuid4(),
                    document_id=document,
                    correlation_id=current_correlation() or uuid4(),
                )
            return Document.model_validate(dict(row))

    def restore_object(self, version: UUID) -> bool:
        """Put back a missing or damaged Bronze object; False when it is intact.

        Bronze is the system of record, so it is restored only from the original
        filesystem source, and only while that source still has the recorded digest.
        """

        with self.engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT v.storage_uri, v.content_sha256, v.size_bytes, v.mime_type, d.source, "
                    "d.source_uri FROM document_versions v JOIN documents d USING (document_id) "
                    "WHERE v.version_id = :id"
                ),
                {"id": version},
            ).first()
        if row is None:
            raise NotFoundError("Version", version)
        uri, sha, size, mime, source, source_uri = row
        if object_matches(self.objects, uri, size, sha):
            return False
        path = readable_source(source, source_uri)
        if path is None:
            raise ConflictError(f"version {version} has no readable source to restore it from")
        with path.open("rb") as stream, TemporaryFile() as snapshot:
            digest, total = hashlib.sha256(), 0
            while block := stream.read(1024 * 1024):
                total += len(block)
                digest.update(block)
                snapshot.write(block)
            if digest.hexdigest() != sha:
                raise ConflictError(
                    f"the source of version {version} has changed; ingest it as a new version"
                )
            snapshot.seek(0)
            return restore_object(self.objects, uri, cast(BinaryIO, snapshot), total, sha, mime)

    def check_health(self) -> None:
        with self.engine.connect() as connection:
            connection.execute(text("SELECT document_id FROM documents LIMIT 0"))
        self.objects.list_buckets()
