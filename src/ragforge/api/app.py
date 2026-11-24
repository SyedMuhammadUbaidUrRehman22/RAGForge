"""Local API. Uploaded bytes are never interpreted as server filesystem paths."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import Body, FastAPI, Header, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from minio.error import S3Error
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from urllib3.exceptions import HTTPError

from ragforge.config import get_settings
from ragforge.domain.contracts import (
    Document,
    DocumentVersion,
    NormalizationRecord,
    NormalizedDocument,
    QuarantineRecord,
)
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.observability import configure_logging, metrics_response
from ragforge.processing.parsers import ParserInfo
from ragforge.processing.service import NormalizationResult, NormalizationService


class ReprocessRequest(BaseModel):
    version_id: UUID | None = Field(default=None, description="Defaults to the current version")
    parser: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z0-9_-]+(@[0-9]+)?$",
        description="Parser name (latest version) or name@version; defaults by MIME type",
    )


def create_app(
    service: IngestionService | None = None, normalization: NormalizationService | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        configure_logging(settings.log_level)
        ingestion = service or IngestionService.from_settings(settings)
        app.state.ingestion = ingestion
        # Both stages share one connection pool and object-storage client.
        app.state.normalization = normalization or NormalizationService(
            ingestion.engine, ingestion.objects, ingestion.settings
        )
        try:
            yield
        finally:
            if service is None:
                ingestion.engine.dispose()

    app = FastAPI(title="RAGForge", lifespan=lifespan)

    @app.exception_handler(KeyError)
    async def missing(request: Request, error: KeyError) -> JSONResponse:
        detail = str(error) if isinstance(error, NotFoundError) else "Document not found"
        return JSONResponse(status_code=404, content={"detail": detail})

    @app.exception_handler(ValueError)
    async def invalid(request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(ConflictError)
    async def conflict(request: Request, error: ConflictError) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(ArtifactIntegrityError)
    async def corrupt(request: Request, error: ArtifactIntegrityError) -> JSONResponse:
        return JSONResponse(
            status_code=500, content={"detail": "Stored artifact failed integrity verification"}
        )

    async def unavailable(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Storage unavailable"})

    for error_type in (SQLAlchemyError, S3Error, HTTPError):
        app.add_exception_handler(error_type, unavailable)

    def ingestion_of(request: Request) -> IngestionService:
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion

    def normalization_of(request: Request) -> NormalizationService:
        normalizer: NormalizationService = request.app.state.normalization
        return normalizer

    @app.post("/documents", response_model=IngestionResult)
    def ingest_document(
        request: Request,
        file: UploadFile,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> IngestionResult:
        filename = file.filename or ""
        return ingestion_of(request).ingest(
            file.file, "upload", upload_uri(filename), filename, x_correlation_id
        )

    @app.get("/documents/{document_id}", response_model=Document)
    def detail(request: Request, document_id: UUID) -> Document:
        return ingestion_of(request).get_document(document_id)

    @app.get("/documents/{document_id}/versions", response_model=list[DocumentVersion])
    def versions(request: Request, document_id: UUID) -> list[DocumentVersion]:
        return ingestion_of(request).versions(document_id)

    @app.delete("/documents/{document_id}", response_model=Document)
    def delete(request: Request, document_id: UUID) -> Document:
        return ingestion_of(request).delete_document(document_id)

    @app.post("/documents/{document_id}/reprocess", response_model=NormalizationResult)
    def reprocess(
        request: Request,
        document_id: UUID,
        body: Annotated[ReprocessRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> NormalizationResult:
        options = body or ReprocessRequest()
        return normalization_of(request).normalize(
            document_id, options.version_id, options.parser, x_correlation_id
        )

    @app.get("/documents/{document_id}/normalizations", response_model=list[NormalizationRecord])
    def normalizations(request: Request, document_id: UUID) -> list[NormalizationRecord]:
        return normalization_of(request).normalizations(document_id)

    @app.get("/documents/{document_id}/quarantine", response_model=list[QuarantineRecord])
    def quarantine(request: Request, document_id: UUID) -> list[QuarantineRecord]:
        return normalization_of(request).quarantine(document_id)

    @app.get("/normalizations/{normalization_id}", response_model=NormalizedDocument)
    def normalized(request: Request, normalization_id: UUID) -> NormalizedDocument:
        return normalization_of(request).get_normalized(normalization_id)

    @app.get("/parsers", response_model=list[ParserInfo])
    def parsers(request: Request) -> list[ParserInfo]:
        return normalization_of(request).parsers()

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        ingestion_of(request).check_health()
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        body, content_type = metrics_response()
        return Response(content=body, headers={"Content-Type": content_type})

    return app


app = create_app()
