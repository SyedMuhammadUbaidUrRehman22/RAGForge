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
from minio.error import S3Error
from pydantic import BaseModel
from sqlalchemy import Connection, Engine, create_engine, text
from structlog.contextvars import bound_contextvars

from ragforge.config import Settings
from ragforge.domain.contracts import Document, DocumentVersion
from ragforge.domain.identity import document_id, version_id
from ragforge.observability import record_stage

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
            Minio(
                settings.minio_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key.get_secret_value(),
                secure=settings.minio_secure,
            ),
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
            connection.execute(
                text(
                    "INSERT INTO pipeline_runs (run_id, correlation_id, status) "
                    "VALUES (:run, :correlation, 'running')"
                ),
                {"run": run, "correlation": correlation},
            )
            connection.execute(
                text(
                    "INSERT INTO stage_attempts "
                    "(attempt_id, run_id, stage, attempt_number, status) "
                    "VALUES (:attempt, :run, 'ingestion', 1, 'running')"
                ),
                {"attempt": attempt, "run": run},
            )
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
                                    "uri": f"s3://{self.settings.bronze_bucket}/{key}",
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
                        self._finish(connection, run, size, perf_counter() - started, outcome)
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
                            connection, run, size, perf_counter() - started, "failed", error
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
        bucket = self.settings.bronze_bucket
        if not self.objects.bucket_exists(bucket):
            try:
                self.objects.make_bucket(bucket)
            except S3Error as error:
                if error.code != "BucketAlreadyOwnedByYou":
                    raise
        try:
            existing = self.objects.stat_object(bucket, key)
        except S3Error as error:
            if error.code != "NoSuchKey":
                raise
        else:
            if existing.size != size or (existing.metadata or {}).get("x-amz-meta-sha256") != sha:
                raise ValueError("existing Bronze object does not match content fingerprint")
            return  # Reuse an orphan left by a previous metadata transaction failure.
        self.objects.put_object(
            bucket, key, stream, size, content_type=mime, metadata={"sha256": sha}
        )

    @staticmethod
    def _finish(
        connection: Connection,
        run: UUID,
        size: int,
        duration: float,
        outcome: str,
        error: Exception | None = None,
    ) -> None:
        values = {
            "run": run,
            "size": size,
            "duration": duration,
            "outcome": outcome,
            "status": "failed" if error else "succeeded",
            "error_type": type(error).__name__ if error else None,
            # Do not persist database URLs, credentials, or source bytes in error text.
            "error_message": "Ingestion failed; inspect service logs." if error else None,
        }
        connection.execute(
            text(
                "UPDATE stage_attempts SET status=:status, finished_at=now(), byte_count=:size, "
                "duration_seconds=:duration, outcome=:outcome, error_type=:error_type, "
                "error_message=:error_message WHERE run_id=:run AND stage='ingestion'"
            ),
            values,
        )
        connection.execute(
            text("UPDATE pipeline_runs SET status=:status, finished_at=now() WHERE run_id=:run"),
            values,
        )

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
            raise KeyError(document)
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
                raise KeyError(document)
            return Document.model_validate(dict(row))

    def check_health(self) -> None:
        with self.engine.connect() as connection:
            connection.execute(text("SELECT document_id FROM documents LIMIT 0"))
        self.objects.list_buckets()
