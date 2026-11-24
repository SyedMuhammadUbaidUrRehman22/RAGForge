"""Synchronous ingestion into immutable Bronze objects and transactional metadata."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryFile
from time import perf_counter
from typing import BinaryIO, Literal, cast
from urllib.parse import quote
from uuid import UUID, uuid4

import structlog
from minio import Minio
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, create_engine, text
from structlog.contextvars import bound_contextvars

from ragforge.config import Settings
from ragforge.domain.contracts import Document, DocumentVersion
from ragforge.domain.errors import NotFoundError
from ragforge.domain.identity import document_id, version_id
from ragforge.observability import record_stage
from ragforge.storage import runs
from ragforge.storage.objects import make_client, object_uri, put_immutable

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
            create_engine(settings.database_url, pool_pre_ping=True),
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
        correlation = correlation_id or uuid4()
        document = document_id(source, source_uri)
        started = perf_counter()
        size = 0
        with self.engine.begin() as connection:
            runs.start_run(connection, run, correlation)
            runs.start_attempt(connection, attempt, run, "ingestion", 1)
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
            return Document.model_validate(dict(row))

    def check_health(self) -> None:
        with self.engine.connect() as connection:
            connection.execute(text("SELECT document_id FROM documents LIMIT 0"))
        self.objects.list_buckets()
