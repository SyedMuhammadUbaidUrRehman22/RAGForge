"""Version-one contracts shared by pipeline stages."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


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


class SourceSpan(Contract):
    """A located region of the source (for example a PDF page) within normalized text."""

    kind: str
    label: str
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)


class NormalizedDocument(Contract):
    """Silver artifact: a pure function of the Bronze bytes and the configuration.

    Run-specific values such as creation time live on `NormalizationRecord`, so the
    serialized artifact is byte-identical whenever the same input is reprocessed.
    Offsets are Unicode code-point offsets into `text`.
    """

    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    source: str
    source_uri: str
    mime_type: str
    content_sha256: Sha256
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    text_sha256: Sha256
    language: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    source_spans: list[SourceSpan] = Field(default_factory=list)
    parser_version: str
    schema_version: str
    fingerprint: Sha256


class NormalizationRecord(Contract):
    """Control-plane row describing one Silver artifact."""

    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    parser_version: str
    schema_version: str
    fingerprint: Sha256
    title: str
    language: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    char_count: int = Field(gt=0)
    text_sha256: Sha256
    storage_uri: str
    artifact_sha256: Sha256
    artifact_bytes: int = Field(gt=0)
    created_at: datetime


class Chunk(Contract):
    """Gold record: an exact slice of one Silver artifact's normalized text.

    `text == normalized.text[start_offset:end_offset]` (Unicode code points), and the
    slice never begins or ends with whitespace. `token_count` is measured by the
    tokenizer named in the chunk set's configuration.
    """

    chunk_id: UUID
    chunk_set_id: UUID
    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    text_sha256: Sha256
    token_count: int = Field(gt=0)
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    fingerprint: Sha256


class ChunkingConfiguration(Contract):
    """Registry entry for one immutable chunking configuration.

    `fingerprint` is the SHA-256 of `configuration` as canonical sorted-key JSON.
    """

    fingerprint: Sha256
    chunker_version: str
    tokenizer_version: str
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)
    configuration: dict[str, JsonValue]
    created_at: datetime


class ChunkSetRecord(Contract):
    """Control-plane row for all chunks of one Silver artifact under one configuration."""

    chunk_set_id: UUID
    normalization_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    fingerprint: Sha256
    chunker_version: str
    tokenizer_version: str
    chunk_size: int = Field(gt=0)
    overlap: int = Field(ge=0)
    chunk_count: int = Field(gt=0)
    token_count: int = Field(gt=0)
    chunks_sha256: Sha256
    created_at: datetime


class EmbeddingModelRecord(Contract):
    """Registry entry for one immutable embedding model configuration.

    `fingerprint` is the SHA-256 of `configuration` as canonical sorted-key JSON, and
    `model_id = UUIDv5(model namespace, fingerprint)`. A model whose weights, prefixes,
    dimension, or input limit change is a new entry; existing vectors keep the old one.
    """

    model_id: UUID
    model: str  # registry selector name@version
    provider: str
    model_name: str
    revision: str | None = None
    dimension: int = Field(gt=0)
    distance: str
    normalized: bool
    max_input_tokens: int | None = Field(default=None, gt=0)
    fingerprint: Sha256
    configuration: dict[str, JsonValue]
    created_at: datetime


class EmbeddingSetRecord(Contract):
    """Control-plane row for the vectors of one chunk set under one embedding configuration.

    Vectors are content-addressed by `(model_id, chunk text SHA-256)` and shared
    between sets; `new_vector_count` counts the vectors this set added.
    """

    embedding_set_id: UUID
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    fingerprint: Sha256
    model_id: UUID
    model: str
    dimension: int = Field(gt=0)
    vector_count: int = Field(gt=0)
    unique_text_count: int = Field(gt=0)
    new_vector_count: int = Field(ge=0)
    vectors_sha256: Sha256
    created_at: datetime


class ChunkEmbedding(Contract):
    """One chunk's vector. `vector_sha256` covers the stored little-endian float32 bytes."""

    chunk_id: UUID
    chunk_index: int = Field(ge=0)
    text_sha256: Sha256
    model_id: UUID
    vector: list[float]
    vector_sha256: Sha256


class StageAttempt(Contract):
    attempt_id: UUID
    run_id: UUID
    stage: str
    attempt_number: int = Field(gt=0)
    status: RecordStatus
    started_at: datetime
    finished_at: datetime | None = None
    outcome: str | None = None
    duration_seconds: float | None = None
    byte_count: int | None = None
    error_type: str | None = None
    error_message: str | None = None


class PipelineRun(Contract):
    """One stage run for one input. Runs recorded before migration 0007 have no subject."""

    run_id: UUID
    correlation_id: UUID
    status: RecordStatus
    started_at: datetime
    finished_at: datetime | None = None
    stage: str | None = None
    document_id: UUID | None = None
    input_type: str | None = None
    input_id: str | None = None
    attempts: list[StageAttempt] = Field(default_factory=list)


class PipelineFailure(Contract):
    """An input whose latest run of a stage failed, with its failure history."""

    stage: str
    input_type: str
    input_id: str
    document_id: UUID | None = None
    latest_run_id: UUID
    latest_status: RecordStatus
    run_count: int = Field(gt=0)
    attempt_count: int = Field(gt=0, description="Failed attempts over every run of the input")
    first_failed_at: datetime
    last_failed_at: datetime
    error_type: str | None = None
    error_message: str | None = None


class Violation(Contract):
    """One failed data-quality rule."""

    rule: str
    message: str
    details: dict[str, JsonValue] = Field(default_factory=dict)


class QuarantineRecord(Contract):
    quarantine_id: UUID
    run_id: UUID
    document_id: UUID | None = None
    version_id: UUID | None = None
    normalization_id: UUID | None = None  # the rejected input of the chunking stage
    chunk_set_id: UUID | None = None  # the rejected input of the embedding stage
    stage: str
    fingerprint: Sha256
    reason: str
    violations: list[Violation] = Field(default_factory=list)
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
    text: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=10, gt=0, le=100)
    filters: dict[str, Any] = Field(default_factory=dict)


class RetrievalHit(Contract):
    """One ranked chunk. `retriever_ranks` holds its rank in each first-stage ranking."""

    rank: int = Field(gt=0)
    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    score: float
    retriever_ranks: dict[str, int] = Field(default_factory=dict)


class RetrievalRun(Contract):
    """A recorded query: configuration fingerprint, corpus digest, and ranked hits."""

    retrieval_run_id: UUID
    correlation_id: UUID
    fingerprint: Sha256
    corpus_sha256: Sha256
    chunk_set_count: int = Field(ge=0)
    query: RetrievalQuery
    hits: list[RetrievalHit]
    duration_seconds: float = Field(ge=0)
    created_at: datetime


class EvaluationExample(Contract):
    example_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    question: str = Field(min_length=1)
    relevant_document_ids: list[UUID] = Field(default_factory=list)
    relevant_chunk_ids: list[UUID] = Field(default_factory=list)
    # Exact passages: a chunk of a relevant document is relevant when it contains one.
    relevant_evidence: list[str] = Field(default_factory=list)


MigrationStatus = Literal["building", "evaluated", "promoted", "rolled_back", "cancelled"]


class ConfigurationComparison(Contract):
    """One retrieval configuration, measured with the incumbent and with the candidate model.

    `better`, `worse`, and `tied` count questions by nDCG@K under the candidate.
    """

    configuration: str
    incumbent_evaluation_run_id: UUID
    candidate_evaluation_run_id: UUID
    incumbent: dict[str, float]
    candidate: dict[str, float]
    better: int = Field(ge=0)
    worse: int = Field(ge=0)
    tied: int = Field(ge=0)


class MigrationReport(Contract):
    """The stored evidence a promotion needs. `passed` is false exactly when `failures` is not
    empty: some metric fell by more than `max_regression`."""

    report_id: UUID
    migration_id: UUID
    dataset: str
    dataset_sha256: Sha256
    corpus_sha256: Sha256
    chunk_set_count: int = Field(gt=0)
    query_count: int = Field(gt=0)
    k: int = Field(gt=0)
    max_regression: float = Field(ge=0, le=1)
    passed: bool
    failures: list[str]
    comparisons: list[ConfigurationComparison]
    created_at: datetime


class MigrationTransition(Contract):
    """One step of a migration: who asked can be found by its correlation ID."""

    from_status: MigrationStatus | None = None
    to_status: MigrationStatus
    report_id: UUID | None = None
    correlation_id: UUID
    note: str | None = None
    created_at: datetime


class ModelMigration(Contract):
    """Replacing the serving embedding model (incumbent) by another one (candidate)."""

    migration_id: UUID
    status: MigrationStatus
    incumbent_model_id: UUID
    incumbent_model: str
    candidate_model_id: UUID
    candidate_model: str
    promoted_report_id: UUID | None = None
    created_at: datetime
    updated_at: datetime
    reports: list[MigrationReport] = Field(default_factory=list)
    transitions: list[MigrationTransition] = Field(default_factory=list)


LakehouseOperation = Literal["sync", "evolve", "backfill", "compact"]


class LakehouseTableState(Contract):
    """One Iceberg table as of one lakehouse commit."""

    table: str
    table_uuid: UUID
    snapshot_id: int
    schema_version: int = Field(ge=1)
    row_count: int = Field(ge=0)
    file_count: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    added_rows: int = Field(ge=0, description="Rows this commit wrote to the table")
    content_sha256: Sha256 | None = None  # state tables only: digest of their rows


class LakehouseCommit(Contract):
    """One consistent set of table snapshots.

    Iceberg commits tables one at a time, so only a snapshot that a commit names counts.
    `source_time` is when PostgreSQL was read; `complete` says nothing was left to export.
    """

    commit_id: int
    run_id: UUID
    operation: LakehouseOperation
    complete: bool
    source_time: datetime
    created_at: datetime
    expired_at: datetime | None = None
    tables: dict[str, LakehouseTableState]


class EvaluationPin(Contract):
    """Which lakehouse commit reproduces the corpus an evaluation run measured.

    `pinned`: the corpus digest recomputed from `commit_id` equals the recorded one.
    `diverged`: no commit reproduces it, because the corpus changed before it was exported.
    `released`: an operator gave the commit up to snapshot retention.
    """

    evaluation_run_id: UUID
    status: Literal["pinned", "diverged", "released"]
    commit_id: int | None = None
    corpus_sha256: Sha256
    chunking_fingerprint: Sha256
    analyzer: str
    model_id: UUID | None = None
    chunk_set_count: int | None = Field(default=None, ge=0)
    chunk_count: int | None = Field(default=None, ge=0)
    note: str | None = None
    created_at: datetime
    updated_at: datetime
