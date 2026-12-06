"""Local API. Uploaded bytes are never interpreted as server filesystem paths."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import UUID

from fastapi import Body, FastAPI, Header, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from minio.error import S3Error
from pydantic import BaseModel, Field
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from sqlalchemy.exc import SQLAlchemyError
from urllib3.exceptions import HTTPError

from ragforge.config import get_settings
from ragforge.domain.contracts import (
    Chunk,
    ChunkEmbedding,
    ChunkingConfiguration,
    ChunkSetRecord,
    Document,
    DocumentVersion,
    EmbeddingModelRecord,
    EmbeddingSetRecord,
    NormalizationRecord,
    NormalizedDocument,
    QuarantineRecord,
    RetrievalRun,
)
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingResult, IndexingService
from ragforge.embeddings.models import EmbedderInfo
from ragforge.embeddings.service import MAX_PAGE as EMBEDDING_PAGE
from ragforge.embeddings.service import EmbeddingResult, EmbeddingService
from ragforge.evaluation.retrieval import RetrievalEvaluator
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.observability import configure_logging, metrics_response
from ragforge.processing.chunking import MAX_CHUNK_SIZE, MIN_CHUNK_SIZE, ChunkerInfo
from ragforge.processing.chunking.service import MAX_PAGE, ChunkingResult, ChunkingService
from ragforge.processing.parsers import ParserInfo
from ragforge.processing.service import NormalizationResult, NormalizationService
from ragforge.retrieval.lexical import LexicalIndexResult, LexicalIndexService
from ragforge.retrieval.rerankers import RerankerInfo
from ragforge.retrieval.service import RetrievalRequest, RetrievalResult, RetrievalService
from ragforge.storage import qdrant

VERSION_SELECTOR = r"^[a-z0-9_-]+(@[0-9]+)?$"


class ReprocessRequest(BaseModel):
    version_id: UUID | None = Field(default=None, description="Defaults to the current version")
    parser: str | None = Field(
        default=None,
        max_length=64,
        pattern=VERSION_SELECTOR,
        description="Parser name (latest version) or name@version; defaults by MIME type",
    )


class ChunkRequest(BaseModel):
    chunker: str | None = Field(
        default=None,
        max_length=64,
        pattern=VERSION_SELECTOR,
        description="Chunker name (latest version) or name@version; defaults to recursive",
    )
    chunk_size: int | None = Field(
        default=None,
        ge=MIN_CHUNK_SIZE,
        le=MAX_CHUNK_SIZE,
        description="Maximum tokens per chunk; defaults to 256",
    )
    overlap: int | None = Field(
        default=None, ge=0, description="Maximum tokens shared with the previous chunk"
    )


class EmbedRequest(BaseModel):
    model: str | None = Field(
        default=None,
        max_length=64,
        pattern=VERSION_SELECTOR,
        description="Embedding model name (latest version) or name@version; defaults to hashing",
    )


class IndexRequest(BaseModel):
    force: bool = Field(
        default=False, description="Upsert points even when the collection already holds them"
    )


def create_app(
    service: IngestionService | None = None,
    normalization: NormalizationService | None = None,
    chunking: ChunkingService | None = None,
    embedding: EmbeddingService | None = None,
    indexing: IndexingService | None = None,
    lexical: LexicalIndexService | None = None,
    retrieval: RetrievalService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = get_settings()
        configure_logging(settings.log_level)
        ingestion = service or IngestionService.from_settings(settings)
        app.state.ingestion = ingestion
        # All stages share one connection pool and object-storage client.
        app.state.normalization = normalization or NormalizationService(
            ingestion.engine, ingestion.objects, ingestion.settings
        )
        app.state.chunking = chunking or ChunkingService(
            ingestion.engine, ingestion.objects, ingestion.settings
        )
        app.state.embedding = embedding or EmbeddingService(ingestion.engine, ingestion.settings)
        app.state.indexing = indexing or IndexingService(
            ingestion.engine, qdrant.make_client(ingestion.settings), ingestion.settings
        )
        app.state.lexical = lexical or LexicalIndexService(ingestion.engine, ingestion.settings)
        app.state.retrieval = retrieval or RetrievalService(
            ingestion.engine, app.state.indexing.client, ingestion.settings
        )
        try:
            yield
        finally:
            if indexing is None:
                app.state.indexing.client.close()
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

    for error_type in (
        SQLAlchemyError,
        S3Error,
        HTTPError,
        ResponseHandlingException,
        UnexpectedResponse,
    ):
        app.add_exception_handler(error_type, unavailable)

    def ingestion_of(request: Request) -> IngestionService:
        ingestion: IngestionService = request.app.state.ingestion
        return ingestion

    def normalization_of(request: Request) -> NormalizationService:
        normalizer: NormalizationService = request.app.state.normalization
        return normalizer

    def chunking_of(request: Request) -> ChunkingService:
        chunker: ChunkingService = request.app.state.chunking
        return chunker

    def embedding_of(request: Request) -> EmbeddingService:
        embedder: EmbeddingService = request.app.state.embedding
        return embedder

    def indexing_of(request: Request) -> IndexingService:
        indexer: IndexingService = request.app.state.indexing
        return indexer

    def lexical_of(request: Request) -> LexicalIndexService:
        indexer: LexicalIndexService = request.app.state.lexical
        return indexer

    def retrieval_of(request: Request) -> RetrievalService:
        retriever: RetrievalService = request.app.state.retrieval
        return retriever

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

    @app.post("/normalizations/{normalization_id}/chunk", response_model=ChunkingResult)
    def chunk(
        request: Request,
        normalization_id: UUID,
        body: Annotated[ChunkRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ChunkingResult:
        options = body or ChunkRequest()
        return chunking_of(request).chunk(
            normalization_id,
            options.chunker,
            options.chunk_size,
            options.overlap,
            x_correlation_id,
        )

    @app.get("/normalizations/{normalization_id}/chunk-sets", response_model=list[ChunkSetRecord])
    def chunk_sets(request: Request, normalization_id: UUID) -> list[ChunkSetRecord]:
        return chunking_of(request).chunk_sets(normalization_id)

    @app.get("/chunk-sets/{chunk_set_id}", response_model=ChunkSetRecord)
    def chunk_set(request: Request, chunk_set_id: UUID) -> ChunkSetRecord:
        return chunking_of(request).chunk_set(chunk_set_id)

    @app.get("/chunk-sets/{chunk_set_id}/chunks", response_model=list[Chunk])
    def chunks(
        request: Request,
        chunk_set_id: UUID,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 100,
    ) -> list[Chunk]:
        return chunking_of(request).chunks(chunk_set_id, offset, limit)

    @app.get("/chunks/{chunk_id}", response_model=Chunk)
    def chunk_detail(request: Request, chunk_id: UUID) -> Chunk:
        return chunking_of(request).get_chunk(chunk_id)

    @app.get("/chunkers", response_model=list[ChunkerInfo])
    def chunkers(request: Request) -> list[ChunkerInfo]:
        return chunking_of(request).chunkers()

    @app.get("/chunking/configurations", response_model=list[ChunkingConfiguration])
    def chunking_configurations(request: Request) -> list[ChunkingConfiguration]:
        return chunking_of(request).configurations()

    @app.post("/chunk-sets/{chunk_set_id}/embed", response_model=EmbeddingResult)
    def embed(
        request: Request,
        chunk_set_id: UUID,
        body: Annotated[EmbedRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> EmbeddingResult:
        options = body or EmbedRequest()
        return embedding_of(request).embed(chunk_set_id, options.model, x_correlation_id)

    @app.get("/chunk-sets/{chunk_set_id}/embedding-sets", response_model=list[EmbeddingSetRecord])
    def embedding_sets(request: Request, chunk_set_id: UUID) -> list[EmbeddingSetRecord]:
        return embedding_of(request).embedding_sets(chunk_set_id)

    @app.get("/embedding-sets/{embedding_set_id}", response_model=EmbeddingSetRecord)
    def embedding_set(request: Request, embedding_set_id: UUID) -> EmbeddingSetRecord:
        return embedding_of(request).embedding_set(embedding_set_id)

    @app.get("/embedding-sets/{embedding_set_id}/vectors", response_model=list[ChunkEmbedding])
    def embedding_vectors(
        request: Request,
        embedding_set_id: UUID,
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=EMBEDDING_PAGE)] = 100,
    ) -> list[ChunkEmbedding]:
        return embedding_of(request).vectors(embedding_set_id, offset, limit)

    @app.post("/embedding-sets/{embedding_set_id}/index", response_model=IndexingResult)
    def index(
        request: Request,
        embedding_set_id: UUID,
        body: Annotated[IndexRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> IndexingResult:
        options = body or IndexRequest()
        return indexing_of(request).index(embedding_set_id, options.force, x_correlation_id)

    @app.get("/embedders", response_model=list[EmbedderInfo])
    def embedders(request: Request) -> list[EmbedderInfo]:
        return embedding_of(request).embedders()

    @app.get("/embedding/models", response_model=list[EmbeddingModelRecord])
    def embedding_models(request: Request) -> list[EmbeddingModelRecord]:
        return embedding_of(request).models()

    @app.post("/chunk-sets/{chunk_set_id}/lexical-index", response_model=LexicalIndexResult)
    def lexical_index(
        request: Request,
        chunk_set_id: UUID,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> LexicalIndexResult:
        return lexical_of(request).index(chunk_set_id, x_correlation_id)

    @app.post("/retrieve", response_model=RetrievalResult)
    def retrieve(
        request: Request,
        body: RetrievalRequest,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> RetrievalResult:
        return retrieval_of(request).retrieve(body, correlation_id=x_correlation_id)

    @app.get("/retrieval-runs/{retrieval_run_id}", response_model=RetrievalRun)
    def retrieval_run(request: Request, retrieval_run_id: UUID) -> RetrievalRun:
        return retrieval_of(request).retrieval_run(retrieval_run_id)

    @app.get("/rerankers", response_model=list[RerankerInfo])
    def rerankers(request: Request) -> list[RerankerInfo]:
        return retrieval_of(request).reranker_info()

    @app.get("/evaluation-runs")
    def evaluation_runs(request: Request) -> list[dict[str, Any]]:
        return RetrievalEvaluator(retrieval_of(request)).runs()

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
