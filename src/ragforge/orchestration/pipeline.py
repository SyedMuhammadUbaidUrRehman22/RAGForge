"""Per-document pipeline stages over authoritative checkpoints, independent of Dagster.

Each stage resolves its input from the previous stage's deterministic output for
the document's current version under default configurations, asks the stage's
checkpoint whether that output already exists, and runs the stage only when it
does not. A finished stage is never repeated, whoever resumes the pipeline: a
Dagster retry or re-execution, a backfill, a schedule, or the CLI. Checkpoints
read PostgreSQL only, so skipping finished work reads no objects or vectors.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from opentelemetry import trace
from pydantic import BaseModel
from sqlalchemy import Engine, text

from ragforge.config import Settings
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService, readable_source
from ragforge.observability.tracing import correlation_scope, current_correlation, span
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.processing.stage import Checkpoint
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.storage import qdrant
from ragforge.storage.database import make_engine
from ragforge.storage.objects import make_client

Stage = Literal[
    "ingestion", "normalization", "chunking", "lexical_indexing", "embedding", "indexing"
]
STAGES: tuple[Stage, ...] = (
    "ingestion",
    "normalization",
    "chunking",
    "lexical_indexing",
    "embedding",
    "indexing",
)
UPSTREAM: dict[Stage, Stage | None] = {
    "ingestion": None,
    "normalization": "ingestion",
    "chunking": "normalization",
    "lexical_indexing": "chunking",
    "embedding": "chunking",
    "indexing": "embedding",
}
StageStatus = Literal["created", "unchanged", "quarantined", "skipped"]
CheckpointStatus = Literal["done", "quarantined", "pending", "blocked"]


@dataclass(frozen=True)
class Services:
    ingestion: IngestionService
    normalization: NormalizationService
    chunking: ChunkingService
    embedding: EmbeddingService
    indexing: IndexingService
    lexical: LexicalIndexService

    @classmethod
    def from_settings(cls, settings: Settings) -> "Services":
        """Every service over one engine, one object client, and one Qdrant client."""

        engine = make_engine(settings)
        objects = make_client(settings)
        return cls(
            IngestionService(engine, objects, settings),
            NormalizationService(engine, objects, settings),
            ChunkingService(engine, objects, settings),
            EmbeddingService(engine, settings),
            IndexingService(engine, qdrant.make_client(settings), settings),
            LexicalIndexService(engine, settings),
        )

    @property
    def engine(self) -> Engine:
        return self.ingestion.engine

    def close(self) -> None:
        self.indexing.client.close()
        engines = {
            id(service.engine): service.engine
            for service in (
                self.ingestion,
                self.normalization,
                self.chunking,
                self.embedding,
                self.indexing,
                self.lexical,
            )
        }
        for engine in engines.values():
            engine.dispose()


class StageReport(BaseModel):
    """What one stage did for one document."""

    stage: Stage
    document_id: UUID
    status: StageStatus
    input_id: str | None = None
    """The version, normalization, chunk set, or embedding set read; a source URI for ingestion."""
    output_id: UUID | None = None
    quarantine_id: UUID | None = None
    run_id: UUID | None = None
    """None when a checkpoint showed the work was already done, so no run was recorded."""
    attempts: int = 0
    reason: str | None = None

    @property
    def proceeds(self) -> bool:
        return self.status in ("created", "unchanged")


class DocumentChange(BaseModel):
    document_id: UUID
    current_version_id: UUID | None
    lifecycle_state: str
    updated_at: datetime


class StageCheckpoint(BaseModel):
    stage: Stage
    state: CheckpointStatus
    input_id: str | None = None
    output_id: UUID | None = None
    quarantine_id: UUID | None = None
    reason: str | None = None


class DocumentStatus(BaseModel):
    document_id: UUID
    source: str
    source_uri: str
    lifecycle_state: str
    current_version_id: UUID | None
    complete: bool
    stages: list[StageCheckpoint]


@dataclass(frozen=True)
class _Document:
    document_id: UUID
    source: str
    source_uri: str
    lifecycle_state: str
    current_version_id: UUID | None


class DocumentPipeline:
    """Run stages for one document with default configurations and a selectable model."""

    def __init__(self, services: Services, model: str | None = None) -> None:
        self.services = services
        self.model = model

    def run(
        self,
        document: UUID,
        stages: Iterable[Stage] = STAGES,
        correlation_id: UUID | None = None,
    ) -> list[StageReport]:
        """Run the selected stages in dependency order.

        A stage whose upstream was quarantined or skipped is not attempted; the
        first such stage is reported. Stage errors propagate after the stage has
        recorded them, leaving earlier stages' work in place for a resume.
        """

        selected = set(stages)
        reports: list[StageReport] = []
        blocked: set[Stage] = set()
        # One correlation ID for every stage of the run, so they share one trace.
        correlation = correlation_id or current_correlation() or uuid4()
        with (
            correlation_scope(correlation),
            span(
                "pipeline.run",
                {
                    "ragforge.document_id": str(document),
                    "ragforge.stages": [stage for stage in STAGES if stage in selected],
                },
            ) as current,
        ):
            for stage in STAGES:
                if stage not in selected:
                    continue
                upstream = UPSTREAM[stage]
                if upstream in blocked:
                    blocked.add(stage)
                    current.add_event("stage_blocked", {"ragforge.stage": stage})
                    continue
                report = self.run_stage(stage, document, correlation)
                reports.append(report)
                if not report.proceeds:
                    blocked.add(stage)
            current.set_attribute("ragforge.stages_run", len(reports))
        return reports

    def run_stage(
        self, stage: Stage, document: UUID, correlation_id: UUID | None = None
    ) -> StageReport:
        match stage:
            case "ingestion":
                return self.ingest(document, correlation_id)
            case "normalization":
                return self.normalize(document, correlation_id)
            case "chunking":
                return self.chunk(document, correlation_id)
            case "lexical_indexing":
                return self.lexical_index(document, correlation_id)
            case "embedding":
                return self.embed(document, correlation_id)
            case "indexing":
                return self.index(document, correlation_id)

    def ingest(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        """Re-read a filesystem source when it is readable here; otherwise keep Bronze.

        Uploads have no source to re-read, and a deleted document is never
        reactivated by a replay: only an explicit ingest does that.
        """

        record = self._document(document)
        report = StageReport(
            stage="ingestion",
            document_id=document,
            status="unchanged",
            input_id=record.source_uri,
            output_id=record.current_version_id,
        )
        if record.lifecycle_state == "deleted":
            return report.model_copy(update={"status": "skipped", "reason": "document is deleted"})
        path = readable_source(record.source, record.source_uri)
        if path is None:
            return report.model_copy(
                update={"reason": "source is not readable here; kept the current Bronze version"}
            )
        result = self.services.ingestion.ingest_file(path, correlation_id)
        return report.model_copy(
            update={
                "status": result.outcome,
                "output_id": result.version_id,
                "run_id": result.run_id,
                "attempts": 1,
            }
        )

    def normalize(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        report = StageReport(stage="normalization", document_id=document, status="skipped")
        try:
            done = self._finished(report, self.services.normalization.checkpoint(document))
            if done is not None:
                return done
            result = self.services.normalization.normalize(document, correlation_id=correlation_id)
        except ConflictError as error:
            return report.model_copy(update={"reason": str(error)})
        return report.model_copy(
            update={
                "status": result.outcome,
                "input_id": str(result.version_id),
                "output_id": result.normalization_id,
                "quarantine_id": result.quarantine_id,
                "run_id": result.run_id,
                "attempts": result.attempts,
            }
        )

    def chunk(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        report = StageReport(stage="chunking", document_id=document, status="skipped")
        try:
            upstream = self.services.normalization.checkpoint(document)
            if (blocked := _blocked(report, upstream)) is not None:
                return blocked
            done = self._finished(report, self.services.chunking.checkpoint(upstream.output_id))
            if done is not None:
                return done
            result = self.services.chunking.chunk(upstream.output_id, correlation_id=correlation_id)
        except ConflictError as error:
            return report.model_copy(update={"reason": str(error)})
        return report.model_copy(
            update={
                "status": result.outcome,
                "input_id": str(result.normalization_id),
                "output_id": result.chunk_set_id,
                "quarantine_id": result.quarantine_id,
                "run_id": result.run_id,
                "attempts": result.attempts,
            }
        )

    def lexical_index(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        report = StageReport(stage="lexical_indexing", document_id=document, status="skipped")
        try:
            upstream = self._chunked(document)
            if (blocked := _blocked(report, upstream)) is not None:
                return blocked
            done = self._finished(report, self.services.lexical.checkpoint(upstream.output_id))
            if done is not None:
                return done
            result = self.services.lexical.index(upstream.output_id, correlation_id)
        except ConflictError as error:
            return report.model_copy(update={"reason": str(error)})
        return report.model_copy(
            update={
                "status": result.outcome,
                "input_id": str(result.chunk_set_id),
                "output_id": result.chunk_set_id,
                "run_id": result.run_id,
                "attempts": result.attempts,
            }
        )

    def embed(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        report = StageReport(stage="embedding", document_id=document, status="skipped")
        try:
            upstream = self._chunked(document)
            if (blocked := _blocked(report, upstream)) is not None:
                return blocked
            checkpoint = self.services.embedding.checkpoint(upstream.output_id, self.model)
            if (done := self._finished(report, checkpoint)) is not None:
                return done
            result = self.services.embedding.embed(upstream.output_id, self.model, correlation_id)
        except ConflictError as error:
            return report.model_copy(update={"reason": str(error)})
        return report.model_copy(
            update={
                "status": result.outcome,
                "input_id": str(result.chunk_set_id),
                "output_id": result.embedding_set_id,
                "quarantine_id": result.quarantine_id,
                "run_id": result.run_id,
                "attempts": result.attempts,
            }
        )

    def index(self, document: UUID, correlation_id: UUID | None = None) -> StageReport:
        report = StageReport(stage="indexing", document_id=document, status="skipped")
        try:
            upstream = self._embedded(document)
            if (blocked := _blocked(report, upstream)) is not None:
                return blocked
            done = self._finished(report, self.services.indexing.checkpoint(upstream.output_id))
            if done is not None:
                return done
            result = self.services.indexing.index(upstream.output_id, correlation_id=correlation_id)
        except ConflictError as error:
            return report.model_copy(update={"reason": str(error)})
        return report.model_copy(
            update={
                "status": result.outcome,
                "input_id": str(result.embedding_set_id),
                "output_id": result.embedding_set_id,
                "run_id": result.run_id,
                "attempts": result.attempts,
            }
        )

    def changes(self, since: datetime | None, limit: int = 500) -> list[DocumentChange]:
        """Documents whose state changed after `since` (every document when None), oldest
        first. Ingestion and deletion set `updated_at`, so this is the change feed."""

        with self.services.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT document_id, current_version_id, lifecycle_state, updated_at "
                    "FROM documents WHERE CAST(:since AS timestamptz) IS NULL "
                    "OR updated_at > :since ORDER BY updated_at, document_id LIMIT :limit"
                ),
                {"since": since, "limit": limit},
            ).mappings()
            return [DocumentChange.model_validate(dict(row)) for row in rows]

    def documents_created_between(self, start: datetime, end: datetime) -> list[UUID]:
        """Active documents whose current version was first ingested in [start, end)."""

        with self.services.engine.connect() as connection:
            return list(
                connection.scalars(
                    text(
                        "SELECT d.document_id FROM documents d JOIN document_versions v "
                        "ON v.version_id = d.current_version_id WHERE d.lifecycle_state = 'active' "
                        "AND v.created_at >= :start AND v.created_at < :end "
                        "ORDER BY v.created_at, d.document_id"
                    ),
                    {"start": start, "end": end},
                )
            )

    def status(self, document: UUID) -> DocumentStatus:
        """Every stage's checkpoint for the current version, reading metadata only."""

        record = self._document(document)
        stages: list[StageCheckpoint] = []
        if record.lifecycle_state == "deleted":
            stages = [
                StageCheckpoint(stage=stage, state="blocked", reason="document is deleted")
                for stage in STAGES
            ]
        else:
            stages.append(
                StageCheckpoint(
                    stage="ingestion",
                    state="done",
                    input_id=record.source_uri,
                    output_id=record.current_version_id,
                )
            )
            checkpoints: dict[Stage, StageCheckpoint] = {"ingestion": stages[0]}
            for stage in STAGES[1:]:
                upstream = checkpoints[UPSTREAM[stage] or "ingestion"]
                if upstream.state != "done":
                    entry = StageCheckpoint(
                        stage=stage, state="blocked", reason=f"{upstream.stage} is not done"
                    )
                else:
                    entry = _entry(stage, self._checkpoint(stage, document, upstream))
                checkpoints[stage] = entry
                stages.append(entry)
        return DocumentStatus(
            document_id=record.document_id,
            source=record.source,
            source_uri=record.source_uri,
            lifecycle_state=record.lifecycle_state,
            current_version_id=record.current_version_id,
            complete=all(stage.state == "done" for stage in stages),
            stages=stages,
        )

    def _checkpoint(self, stage: Stage, document: UUID, upstream: StageCheckpoint) -> Checkpoint:
        assert upstream.output_id is not None
        match stage:
            case "normalization":
                return self.services.normalization.checkpoint(document)
            case "chunking":
                return self.services.chunking.checkpoint(upstream.output_id)
            case "lexical_indexing":
                return self.services.lexical.checkpoint(upstream.output_id)
            case "embedding":
                return self.services.embedding.checkpoint(upstream.output_id, self.model)
            case "indexing":
                return self.services.indexing.checkpoint(upstream.output_id)
        raise ValueError(f"stage {stage} has no checkpoint")

    def _chunked(self, document: UUID) -> Checkpoint:
        normalized = self.services.normalization.checkpoint(document)
        if normalized.state != "done":
            return normalized
        return self.services.chunking.checkpoint(normalized.output_id)

    def _embedded(self, document: UUID) -> Checkpoint:
        chunked = self._chunked(document)
        if chunked.state != "done":
            return chunked
        return self.services.embedding.checkpoint(chunked.output_id, self.model)

    @staticmethod
    def _finished(report: StageReport, checkpoint: Checkpoint) -> StageReport | None:
        if checkpoint.state == "pending":
            return None
        trace.get_current_span().add_event(
            "stage_skipped",
            {"ragforge.stage": report.stage, "ragforge.checkpoint_state": checkpoint.state},
        )
        return report.model_copy(
            update={
                "status": "unchanged" if checkpoint.state == "done" else "quarantined",
                "input_id": str(checkpoint.input_id),
                "output_id": checkpoint.output_id if checkpoint.state == "done" else None,
                "quarantine_id": checkpoint.quarantine_id,
            }
        )

    def _document(self, document: UUID) -> _Document:
        with self.services.engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT document_id, source, source_uri, lifecycle_state, current_version_id "
                    "FROM documents WHERE document_id = :id"
                ),
                {"id": document},
            ).first()
        if row is None:
            raise NotFoundError("Document", document)
        return _Document(*row)


def _blocked(report: StageReport, upstream: Checkpoint) -> StageReport | None:
    if upstream.state == "done":
        return None
    reason = (
        f"{upstream.stage} is {'quarantined' if upstream.state == 'quarantined' else 'not done'}"
    )
    return report.model_copy(update={"reason": reason})


def _entry(stage: Stage, checkpoint: Checkpoint) -> StageCheckpoint:
    return StageCheckpoint(
        stage=stage,
        state=checkpoint.state,
        input_id=str(checkpoint.input_id),
        output_id=checkpoint.output_id,
        quarantine_id=checkpoint.quarantine_id,
    )
