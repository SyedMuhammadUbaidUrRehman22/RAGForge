"""Local API. Uploaded bytes are never interpreted as server filesystem paths."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any
from uuid import UUID

from fastapi import Body, FastAPI, Header, Path, Query, Request, UploadFile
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
    MigrationReport,
    ModelMigration,
    NormalizationRecord,
    NormalizedDocument,
    PipelineFailure,
    PipelineRun,
    QuarantineRecord,
    RecordStatus,
    RetrievalRun,
)
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingResult, IndexingService
from ragforge.embeddings.models import EmbedderInfo
from ragforge.embeddings.service import MAX_PAGE as EMBEDDING_PAGE
from ragforge.embeddings.service import EmbeddingResult, EmbeddingService
from ragforge.evaluation.retrieval import RetrievalEvaluator, load_dataset
from ragforge.events.dead_letters import MAX_LIMIT as DEAD_LETTER_PAGE
from ragforge.events.dead_letters import (
    DeadLetter,
    DeadLetterFilter,
    DeadLetterQueue,
    DeadLetterStatus,
    EventStatus,
)
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.observability import configure_logging, metrics_response
from ragforge.observability.database import instrument_engine
from ragforge.observability.http import ObservedFastAPI
from ragforge.observability.state import register_state_metrics, unregister_state_metrics
from ragforge.observability.tracing import configure_tracing
from ragforge.orchestration.history import MAX_LIMIT, RunHistory
from ragforge.orchestration.lineage import Lineage, LineageService
from ragforge.orchestration.model_migration import (
    DEFAULT_MAX_REGRESSION,
    BuildReport,
    CoverageSummary,
    ModelMigrations,
    ModelOverview,
    ServingChange,
)
from ragforge.orchestration.pipeline import (
    STAGES,
    DocumentPipeline,
    DocumentStatus,
    Services,
    Stage,
    StageReport,
)
from ragforge.orchestration.reconciliation import CHECKS, Check, Reconciler, ReconciliationReport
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
        description="Embedding model name (latest version) or name@version; defaults to the one "
        "that serves",
    )


class IndexRequest(BaseModel):
    force: bool = Field(
        default=False, description="Upsert points even when the collection already holds them"
    )


class PipelineRequest(BaseModel):
    stages: list[Stage] | None = Field(
        default=None, description="Stages to run in dependency order; defaults to every stage"
    )
    model: str | None = Field(
        default=None,
        max_length=64,
        pattern=VERSION_SELECTOR,
        description="Embedding model selector; defaults to the serving model",
    )


class ReconcileRequest(BaseModel):
    repair: bool = Field(default=False, description="Repair what is found; default reports only")
    checks: list[Check] | None = Field(default=None, description="Defaults to every check")
    abandoned_after_seconds: int | None = Field(
        default=None, ge=0, description="Defaults to RAGFORGE_ABANDONED_RUN_SECONDS"
    )
    garbage_retention_seconds: int | None = Field(
        default=None, ge=0, description="Defaults to RAGFORGE_GARBAGE_RETENTION_SECONDS"
    )


class ReplayRequest(BaseModel):
    where: DeadLetterFilter = Field(
        description="Which open dead letters to replay; {} replays every one, up to the limit"
    )
    limit: int = Field(default=100, ge=1, le=DEAD_LETTER_PAGE)
    note: str | None = Field(default=None, max_length=1000)


class ReplayResult(BaseModel):
    replayed: list[UUID]


class DiscardRequest(BaseModel):
    note: str = Field(min_length=1, max_length=1000, description="Why it needs no replay")


class MigrateRequest(BaseModel):
    candidate: str = Field(
        max_length=64,
        pattern=VERSION_SELECTOR,
        description="Model that may replace the serving one",
    )
    note: str | None = Field(default=None, max_length=1000)


class BuildRequest(BaseModel):
    document_ids: list[UUID] | None = Field(
        default=None, min_length=1, description="Only these documents; defaults to the corpus"
    )
    limit: int = Field(
        default=100, ge=1, le=1000, description="Documents to index in this request; repeat it"
    )


class EvaluateRequest(BaseModel):
    k: int = Field(default=10, ge=1, le=100)
    max_regression: float = Field(
        default=DEFAULT_MAX_REGRESSION,
        ge=0,
        le=1,
        description="Loss of recall@K or nDCG@K, in any configuration, that still passes",
    )


class PromoteRequest(BaseModel):
    accept_quarantined: bool = Field(
        default=False, description="Accept documents whose text the candidate rejects"
    )
    note: str | None = Field(default=None, max_length=1000)


class MigrationNote(BaseModel):
    note: str = Field(min_length=1, max_length=1000, description="Why")


class MigrationStatusReport(BaseModel):
    migration: ModelMigration
    coverage: dict[str, CoverageSummary]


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
        configure_tracing(settings)
        ingestion = service or IngestionService.from_settings(settings)
        # Idempotent: also covers an injected service whose engine was built elsewhere.
        instrument_engine(ingestion.engine)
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
        app.state.services = Services(
            ingestion,
            app.state.normalization,
            app.state.chunking,
            app.state.embedding,
            app.state.indexing,
            app.state.lexical,
        )
        app.state.history = RunHistory(ingestion.engine)
        app.state.dead_letters = DeadLetterQueue(ingestion.engine)
        app.state.reconciler = Reconciler(app.state.services, ingestion.settings)
        app.state.lineage = LineageService(app.state.services)
        app.state.migrations = ModelMigrations(app.state.services, app.state.retrieval)
        if ingestion.settings.state_metrics:
            # Pipeline state derived from PostgreSQL, whichever process did the work (ADR-014).
            register_state_metrics(ingestion.engine, ingestion.settings)
        try:
            yield
        finally:
            if ingestion.settings.state_metrics:
                unregister_state_metrics()
            if indexing is None:
                app.state.indexing.client.close()
            if service is None:
                ingestion.engine.dispose()

    app = ObservedFastAPI(title="RAGForge", lifespan=lifespan)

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

    def pipeline_of(request: Request, model: str | None = None) -> DocumentPipeline:
        return DocumentPipeline(request.app.state.services, model)

    def history_of(request: Request) -> RunHistory:
        history: RunHistory = request.app.state.history
        return history

    def dead_letters_of(request: Request) -> DeadLetterQueue:
        queue: DeadLetterQueue = request.app.state.dead_letters
        return queue

    def reconciler_of(request: Request) -> Reconciler:
        reconciler: Reconciler = request.app.state.reconciler
        return reconciler

    def lineage_of(request: Request) -> LineageService:
        lineage: LineageService = request.app.state.lineage
        return lineage

    def migrations_of(request: Request) -> ModelMigrations:
        migrations: ModelMigrations = request.app.state.migrations
        return migrations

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

    @app.get("/models/embeddings", response_model=list[ModelOverview])
    def model_overview(request: Request) -> list[ModelOverview]:
        """Every known model, the serving one first, and how much of the corpus it covers."""

        return migrations_of(request).models()

    @app.post("/models/embeddings/migrate", response_model=ModelMigration)
    def start_migration(
        request: Request,
        body: MigrateRequest,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ModelMigration:
        """Open a migration from the serving model to a candidate. Embeds nothing yet."""

        return migrations_of(request).start(body.candidate, body.note, x_correlation_id)

    @app.get("/models/embeddings/migrations", response_model=list[ModelMigration])
    def model_migrations(
        request: Request, limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 50
    ) -> list[ModelMigration]:
        return migrations_of(request).migrations(limit)

    @app.get("/models/embeddings/migrations/{migration_id}", response_model=MigrationStatusReport)
    def model_migration(request: Request, migration_id: UUID) -> MigrationStatusReport:
        """One migration with its reports, its transitions, and the coverage of both models."""

        migrations = migrations_of(request)
        return MigrationStatusReport(
            migration=migrations.migration(migration_id),
            coverage=migrations.coverage(migration_id),
        )

    @app.post("/models/embeddings/migrations/{migration_id}/build", response_model=BuildReport)
    def build_candidate(
        request: Request,
        migration_id: UUID,
        body: Annotated[BuildRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> BuildReport:
        """Index the next documents with the candidate. Repeat until none are pending."""

        body = body or BuildRequest()
        return migrations_of(request).build(
            migration_id,
            documents=body.document_ids,
            limit=body.limit,
            correlation_id=x_correlation_id,
        )

    @app.post(
        "/models/embeddings/migrations/{migration_id}/evaluate", response_model=MigrationReport
    )
    def evaluate_candidate(
        request: Request,
        migration_id: UUID,
        body: Annotated[EvaluateRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> MigrationReport:
        """Compare both models on RAGFORGE_EVALUATION_DATASET and store the report."""

        body = body or EvaluateRequest()
        settings = ingestion_of(request).settings
        if settings.evaluation_dataset is None:
            raise ConflictError("RAGFORGE_EVALUATION_DATASET is not set on the server")
        dataset = load_dataset(
            settings.evaluation_dataset,
            settings.evaluation_root or settings.evaluation_dataset.parent,
        )
        return migrations_of(request).evaluate(
            migration_id,
            dataset,
            k=body.k,
            max_regression=body.max_regression,
            correlation_id=x_correlation_id,
        )

    @app.post("/models/embeddings/migrations/{migration_id}/promote", response_model=ServingChange)
    def promote_candidate(
        request: Request,
        migration_id: UUID,
        body: Annotated[PromoteRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ServingChange:
        """Serve the candidate. Needs a stored report that passed and a complete index."""

        body = body or PromoteRequest()
        return migrations_of(request).promote(
            migration_id,
            body.note,
            accept_quarantined=body.accept_quarantined,
            correlation_id=x_correlation_id,
        )

    @app.post("/models/embeddings/migrations/{migration_id}/rollback", response_model=ServingChange)
    def roll_back(
        request: Request,
        migration_id: UUID,
        body: MigrationNote,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ServingChange:
        """Serve the previous model again, at once."""

        return migrations_of(request).rollback(
            migration_id, body.note, correlation_id=x_correlation_id
        )

    @app.post("/models/embeddings/migrations/{migration_id}/cancel", response_model=ModelMigration)
    def cancel_migration(
        request: Request,
        migration_id: UUID,
        body: MigrationNote,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ModelMigration:
        return migrations_of(request).cancel(
            migration_id, body.note, correlation_id=x_correlation_id
        )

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

    @app.get("/retrieval-runs/{retrieval_run_id}/hits/{rank}/lineage", response_model=Lineage)
    def hit_lineage(
        request: Request,
        retrieval_run_id: UUID,
        rank: Annotated[int, Path(ge=1)],
        verify: bool = False,
    ) -> Lineage:
        """Trace one hit to its original bytes; `verify` proves each step from stored data."""

        return lineage_of(request).trace_hit(retrieval_run_id, rank, verify=verify)

    @app.get("/chunks/{chunk_id}/lineage", response_model=Lineage)
    def chunk_lineage(request: Request, chunk_id: UUID, verify: bool = False) -> Lineage:
        return lineage_of(request).trace_chunk(chunk_id, verify=verify)

    @app.get("/rerankers", response_model=list[RerankerInfo])
    def rerankers(request: Request) -> list[RerankerInfo]:
        return retrieval_of(request).reranker_info()

    @app.get("/evaluation-runs")
    def evaluation_runs(request: Request) -> list[dict[str, Any]]:
        return RetrievalEvaluator(retrieval_of(request)).runs()

    @app.get("/documents/{document_id}/pipeline", response_model=DocumentStatus)
    def pipeline_status(
        request: Request, document_id: UUID, model: str | None = None
    ) -> DocumentStatus:
        """Each stage's checkpoint for the current version; reads metadata only."""

        return pipeline_of(request, model).status(document_id)

    @app.post("/documents/{document_id}/pipeline", response_model=list[StageReport])
    def run_pipeline(
        request: Request,
        document_id: UUID,
        body: Annotated[PipelineRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> list[StageReport]:
        """Run or resume a document's stages; finished stages are skipped without a run."""

        body = body or PipelineRequest()
        return pipeline_of(request, body.model).run(
            document_id, body.stages or STAGES, x_correlation_id
        )

    @app.get("/pipeline/runs/{run_id}", response_model=PipelineRun)
    def pipeline_run(request: Request, run_id: UUID) -> PipelineRun:
        return history_of(request).run(run_id)

    @app.get("/pipeline/runs", response_model=list[PipelineRun])
    def pipeline_runs(
        request: Request,
        correlation_id: UUID | None = None,
        document_id: UUID | None = None,
        stage: Annotated[str | None, Query(max_length=64, pattern=r"^[a-z_]+$")] = None,
        status: RecordStatus | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 50,
    ) -> list[PipelineRun]:
        return history_of(request).runs(
            correlation_id=correlation_id,
            document_id=document_id,
            stage=stage,
            status=status.value if status else None,
            limit=limit,
        )

    @app.get("/pipeline/failures", response_model=list[PipelineFailure])
    def pipeline_failures(
        request: Request,
        stage: Annotated[str | None, Query(max_length=64, pattern=r"^[a-z_]+$")] = None,
        include_resolved: bool = False,
        limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 100,
    ) -> list[PipelineFailure]:
        """Inputs whose latest run failed, with attempt counts and failure times."""

        return history_of(request).failures(
            stage=stage, include_resolved=include_resolved, limit=limit
        )

    @app.post("/reconciliation", response_model=ReconciliationReport)
    def reconcile(
        request: Request,
        body: Annotated[ReconcileRequest | None, Body()] = None,
        x_correlation_id: Annotated[UUID | None, Header()] = None,
    ) -> ReconciliationReport:
        body = body or ReconcileRequest()
        return reconciler_of(request).reconcile(
            repair=body.repair,
            checks=body.checks or CHECKS,
            abandoned_after_seconds=body.abandoned_after_seconds,
            garbage_retention_seconds=body.garbage_retention_seconds,
            correlation_id=x_correlation_id,
        )

    @app.get("/reconciliation/reports", response_model=list[ReconciliationReport])
    def reconciliation_reports(
        request: Request, limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = 20
    ) -> list[ReconciliationReport]:
        return reconciler_of(request).reports(limit)

    @app.get("/reconciliation/reports/{run_id}", response_model=ReconciliationReport)
    def reconciliation_report(request: Request, run_id: UUID) -> ReconciliationReport:
        return reconciler_of(request).report(run_id)

    @app.get("/events/status", response_model=EventStatus)
    def event_status(request: Request) -> EventStatus:
        return dead_letters_of(request).status()

    @app.get("/events/dead-letters", response_model=list[DeadLetter])
    def dead_letters(
        request: Request,
        status: DeadLetterStatus | None = "open",
        consumer: Annotated[str | None, Query(max_length=64)] = None,
        event_type: Annotated[str | None, Query(max_length=64)] = None,
        error_type: Annotated[str | None, Query(max_length=128)] = None,
        document_id: UUID | None = None,
        correlation_id: UUID | None = None,
        limit: Annotated[int, Query(ge=1, le=DEAD_LETTER_PAGE)] = 100,
    ) -> list[DeadLetter]:
        """Events a consumer gave up on, with their failure context, oldest first."""

        where = DeadLetterFilter(
            consumer=consumer,
            event_type=event_type,
            error_type=error_type,
            document_id=document_id,
            correlation_id=correlation_id,
        )
        return dead_letters_of(request).list(where, status, limit)

    @app.post("/events/dead-letters/replay", response_model=ReplayResult)
    def replay_dead_letters(request: Request, body: ReplayRequest) -> ReplayResult:
        """Replay matching open dead letters to the consumer that failed each one."""

        replayed = dead_letters_of(request).replay_matching(body.where, body.limit, body.note)
        return ReplayResult(replayed=list(replayed))

    @app.get("/events/dead-letters/{dead_letter_id}", response_model=DeadLetter)
    def dead_letter(request: Request, dead_letter_id: UUID) -> DeadLetter:
        return dead_letters_of(request).get(dead_letter_id)

    @app.post("/events/dead-letters/{dead_letter_id}/replay", response_model=DeadLetter)
    def replay_dead_letter(request: Request, dead_letter_id: UUID) -> DeadLetter:
        return dead_letters_of(request).replay(dead_letter_id)

    @app.post("/events/dead-letters/{dead_letter_id}/discard", response_model=DeadLetter)
    def discard_dead_letter(
        request: Request, dead_letter_id: UUID, body: DiscardRequest
    ) -> DeadLetter:
        return dead_letters_of(request).discard(dead_letter_id, body.note)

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
