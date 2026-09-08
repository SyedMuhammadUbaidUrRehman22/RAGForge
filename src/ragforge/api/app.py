"""Local M1 API. Uploaded bytes are never interpreted as server filesystem paths."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import FastAPI, Header, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from minio.error import S3Error
from sqlalchemy.exc import SQLAlchemyError
from urllib3.exceptions import HTTPError

from ragforge.config import get_settings
from ragforge.domain.contracts import Document, DocumentVersion
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.observability import configure_logging, metrics_response


def create_app(service: IngestionService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        configure_logging(settings.log_level)
        app.state.ingestion = service or IngestionService.from_settings(settings)
        try:
            yield
        finally:
            if service is None:
                app.state.ingestion.engine.dispose()

    app = FastAPI(title="RAGForge", lifespan=lifespan)

    @app.exception_handler(KeyError)
    async def missing_document(request: Request, error: KeyError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Document not found"})

    @app.exception_handler(ValueError)
    async def invalid_document(request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    async def unavailable(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Storage unavailable"})

    for error_type in (SQLAlchemyError, S3Error, HTTPError):
        app.add_exception_handler(error_type, unavailable)

    @app.post("/documents", response_model=IngestionResult)
    def ingest_document(
        request: Request,
        file: UploadFile,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> IngestionResult:
        filename = file.filename or ""
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion.ingest(
            file.file, "upload", upload_uri(filename), filename, x_correlation_id
        )

    @app.get("/documents/{document_id}", response_model=Document)
    def detail(request: Request, document_id: UUID) -> Document:
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion.get_document(document_id)

    @app.get("/documents/{document_id}/versions", response_model=list[DocumentVersion])
    def versions(request: Request, document_id: UUID) -> list[DocumentVersion]:
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion.versions(document_id)

    @app.delete("/documents/{document_id}", response_model=Document)
    def delete(request: Request, document_id: UUID) -> Document:
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion.delete_document(document_id)

    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        ingestion: IngestionService = request.app.state.ingestion
        ingestion.check_health()
        return {"status": "ok"}

    @app.get("/metrics")
    def metrics() -> Response:
        body, content_type = metrics_response()
        return Response(content=body, headers={"Content-Type": content_type})

    return app


app = create_app()
