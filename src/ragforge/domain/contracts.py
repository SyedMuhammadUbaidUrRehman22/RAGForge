"""Version-one contracts shared by pipeline stages."""

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True)


class LifecycleState(StrEnum):
    ACTIVE = "active"
    DELETED = "deleted"


class RecordStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class SourceDocument(Contract):
    source: str
    source_uri: str
    original_uri: str
    mime_type: str
    source_created_at: datetime | None = None
    source_updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Document(Contract):
    document_id: UUID
    source: str
    source_uri: str
    lifecycle_state: LifecycleState = LifecycleState.ACTIVE
    current_version_id: UUID | None = None
    created_at: datetime
    updated_at: datetime


class DocumentVersion(Contract):
    version_id: UUID
    document_id: UUID
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_uri: str
    mime_type: str
    size_bytes: int | None = Field(default=None, ge=0)
    created_at: datetime


class NormalizedDocument(Contract):
    version_id: UUID
    text: str = Field(min_length=1)
    title: str | None = None
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    parser_version: str
    schema_version: str
    source_offsets: dict[str, int] | None = None


class Chunk(Contract):
    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    chunker_fingerprint: str


class EmbeddingRecord(Contract):
    chunk_id: UUID
    model_id: str
    dimension: int = Field(gt=0)
    vector_reference: str | None = None
    status: RecordStatus
    generated_at: datetime | None = None
    input_fingerprint: str


class PipelineRun(Contract):
    run_id: UUID
    correlation_id: UUID
    status: RecordStatus
    started_at: datetime
    finished_at: datetime | None = None


class StageAttempt(Contract):
    attempt_id: UUID
    run_id: UUID
    stage: str
    attempt_number: int = Field(gt=0)
    status: RecordStatus
    started_at: datetime
    finished_at: datetime | None = None
    error_type: str | None = None
    error_message: str | None = None


class QuarantineRecord(Contract):
    quarantine_id: UUID
    run_id: UUID
    version_id: UUID | None = None
    stage: str
    reason: str
    created_at: datetime


class LineageEdge(Contract):
    edge_id: UUID
    parent_type: str
    parent_id: str
    child_type: str
    child_id: str
    transformation: str
    created_at: datetime


class RetrievalQuery(Contract):
    text: str = Field(min_length=1)
    limit: int = Field(default=10, gt=0, le=100)
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(Contract):
    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    score: float
    rank: int = Field(gt=0)


class RetrievalRun(Contract):
    retrieval_run_id: UUID
    run_id: UUID
    query: RetrievalQuery
    hits: list[RetrievalHit]
    created_at: datetime


class EvaluationExample(Contract):
    example_id: UUID
    question: str = Field(min_length=1)
    relevant_document_ids: list[UUID] = Field(default_factory=list)
    relevant_chunk_ids: list[UUID] = Field(default_factory=list)
