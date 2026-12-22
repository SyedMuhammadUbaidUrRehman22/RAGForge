"""Typed application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_NAME = r"^[a-z0-9][a-z0-9_-]{0,47}$"


class SentenceTransformerSpec(BaseModel):
    """A pinned Sentence Transformers model that the embedding registry may select.

    Every field is part of the model's fingerprint. `revision` must name an immutable
    Hugging Face commit so that the same registry entry always loads the same weights.
    """

    name: str = Field(pattern=MODEL_NAME, description="Registry name, e.g. e5-small-v2")
    version: int = Field(default=1, ge=1)
    model_name: str = Field(min_length=1, description="Hub repository, e.g. intfloat/e5-small-v2")
    revision: str = Field(min_length=7, description="Immutable commit hash of the model repository")
    dimension: int = Field(gt=0, le=65536)
    max_input_tokens: int = Field(gt=0, description="Inputs longer than this are rejected")
    document_prefix: str = ""
    query_prefix: str = ""
    normalize: bool = True
    device: str | None = Field(default=None, description="cpu, cuda, ...; not fingerprinted")


class CrossEncoderSpec(BaseModel):
    """A pinned Sentence Transformers cross-encoder that the reranker registry may select."""

    name: str = Field(pattern=MODEL_NAME, description="Registry name, e.g. ms-marco-minilm")
    version: int = Field(default=1, ge=1)
    model_name: str = Field(min_length=1)
    revision: str = Field(min_length=7, description="Immutable commit hash of the model repository")
    max_input_tokens: int = Field(gt=0)
    device: str | None = Field(default=None, description="cpu, cuda, ...; not fingerprinted")


class Settings(BaseSettings):
    """Settings loaded from RAGFORGE_* environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAGFORGE_", extra="ignore")

    environment: Literal["development", "test", "production"] = "development"
    database_url: str = "postgresql+psycopg://ragforge:ragforge_dev@localhost:5432/ragforge"
    database_connect_timeout_seconds: int = Field(
        default=5,
        ge=1,
        le=300,
        description="Give up opening a metadata-store connection after this long",
    )
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "ragforge"
    minio_secret_key: SecretStr = SecretStr("ragforge_dev_secret")
    minio_secure: bool = False
    bronze_bucket: str = "ragforge-bronze"
    silver_bucket: str = "ragforge-silver"
    max_document_bytes: int = Field(default=100 * 1024 * 1024, gt=0)
    normalization_max_attempts: int = Field(default=3, ge=1, le=10)
    chunking_max_attempts: int = Field(default=3, ge=1, le=10)
    retry_backoff_seconds: float = Field(default=0.5, ge=0)
    embedding_max_attempts: int = Field(default=3, ge=1, le=10)
    embedding_batch_size: int = Field(default=64, ge=1, le=4096)
    default_embedding_model: str = Field(default="hashing", pattern=r"^[a-z0-9_-]+(@[0-9]+)?$")
    sentence_transformer_models: list[SentenceTransformerSpec] = Field(default_factory=list)
    indexing_max_attempts: int = Field(default=3, ge=1, le=10)
    lexical_indexing_max_attempts: int = Field(default=3, ge=1, le=10)
    retrieval_candidate_depth: int = Field(default=100, ge=1, le=1000)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=1000)
    rerank_depth: int = Field(default=50, ge=1, le=1000)
    cross_encoder_models: list[CrossEncoderSpec] = Field(default_factory=list)
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_prefix: str = Field(default="ragforge", pattern=r"^[a-z][a-z0-9_-]{0,31}$")
    qdrant_timeout_seconds: int = Field(default=10, gt=0)
    reconciliation_max_attempts: int = Field(default=3, ge=1, le=10)
    abandoned_run_seconds: int = Field(
        default=6 * 3600, ge=60, description="A run still 'running' after this long is abandoned"
    )
    garbage_retention_seconds: int = Field(
        default=7 * 86400,
        ge=0,
        description="Embedding and lexical index sets of deleted documents and superseded "
        "versions are garbage-collected once unchanged for this long",
    )
    orchestration_max_retries: int = Field(
        default=2, ge=0, le=10, description="Dagster step retries after a stage's own attempts"
    )
    orchestration_retry_delay_seconds: float = Field(default=30.0, ge=0)
    sensor_lookback_seconds: int = Field(
        default=300, ge=0, description="Overlap of the document sensor's updated_at watermark"
    )
    evaluation_dataset: Path | None = Field(
        default=None, description="Retrieval dataset the scheduled evaluation asset runs"
    )
    evaluation_root: Path | None = Field(
        default=None, description="Directory the evaluation dataset's paths are relative to"
    )
    events_enabled: bool = Field(
        default=False,
        description="Write events to the transactional outbox; set it for every process that "
        "ingests or processes documents, and run a relay to publish them",
    )
    kafka_bootstrap_servers: str = Field(
        default="localhost:19092", description="Redpanda or Kafka brokers, comma-separated"
    )
    events_topic_prefix: str = Field(
        default="ragforge",
        pattern=r"^[a-z][a-z0-9_-]{0,47}$",
        description="Prefix of every topic and consumer group",
    )
    events_partitions: int = Field(
        default=6, ge=1, le=1000, description="Partitions of a topic when it is created"
    )
    events_replication_factor: int = Field(default=1, ge=1, le=9)
    events_max_attempts: int = Field(
        default=5, ge=1, le=20, description="Deliveries of a transiently failing event"
    )
    events_retry_backoff_seconds: float = Field(
        default=10.0, ge=0, description="Delay before the second delivery; doubles each time"
    )
    events_retry_max_seconds: float = Field(default=900.0, ge=0)
    events_max_interruptions: int = Field(
        default=3,
        ge=1,
        le=100,
        description="Dead-letter an event whose handling was cut short this many times",
    )
    events_max_handling_seconds: int = Field(
        default=1800,
        ge=10,
        description="A consumer handling one event for longer loses its partitions; keep it "
        "above the longest stage",
    )
    events_relay_poll_seconds: float = Field(default=0.5, gt=0, le=60)
    events_retention_seconds: int = Field(
        default=14 * 86400,
        ge=3600,
        description="Keep published outbox rows and finished deliveries this long; keep it "
        "above the topics' retention",
    )
    lakehouse_bucket: str = Field(
        default="ragforge-lakehouse", description="Object-storage bucket of the Iceberg tables"
    )
    lakehouse_max_attempts: int = Field(default=3, ge=1, le=10)
    lakehouse_batch_entities: int = Field(
        default=500,
        ge=1,
        le=100_000,
        description="Records (chunk sets, runs, ...) of each table exported per lakehouse commit",
    )
    lakehouse_lock_timeout_seconds: int = Field(
        default=60, ge=1, le=3600, description="Wait this long for another lakehouse writer"
    )
    lakehouse_target_file_bytes: int = Field(
        default=128 * 1024 * 1024, ge=1024, description="Target size of an Iceberg data file"
    )
    lakehouse_compaction_min_files: int = Field(
        default=8, ge=2, description="Compact a partition with at least this many small files"
    )
    lakehouse_retention_seconds: int = Field(
        default=30 * 86400,
        ge=0,
        description="Time travel reaches commits at least this far back; pinned ones are kept",
    )
    lakehouse_orphan_grace_seconds: int = Field(
        default=86400,
        ge=0,
        description="Never delete an unreferenced lakehouse file younger than this",
    )
    lakehouse_duckdb_path: Path = Field(
        default=Path("data/ragforge-analytics.duckdb"),
        description="DuckDB file that validation loads a commit into and dbt builds in",
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    service_name: str = Field(
        default="ragforge",
        pattern=r"^[a-z][a-z0-9_.-]{0,62}$",
        description="OpenTelemetry service.name of this process, e.g. ragforge-api",
    )
    otlp_endpoint: str | None = Field(
        default=None,
        description="OTLP/HTTP base URL, e.g. http://localhost:4318; unset exports no traces",
    )
    trace_sample_ratio: float = Field(
        default=1.0, ge=0, le=1, description="Share of new traces sampled; children follow"
    )
    stalled_run_seconds: int = Field(
        default=1800, ge=60, description="A run still 'running' after this long counts as stalled"
    )
    state_metrics: bool = Field(
        default=True, description="Serve PostgreSQL-derived state metrics from /metrics"
    )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""

    return Settings()
