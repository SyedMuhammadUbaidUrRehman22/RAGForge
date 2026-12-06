"""Run every stage for local files, one file at a time, with default configurations.

This is a synchronous convenience for benchmarks and demos; M6 replaces it with
orchestrated jobs. Every stage is idempotent, so rerunning it on an unchanged
corpus does no new work. A quarantine stops the file's later stages.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from pydantic import BaseModel

from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService


class FileBuild(BaseModel):
    path: str
    document_id: str
    stages: dict[str, str]
    """Outcome of each stage that ran: created, unchanged, or quarantined."""


@dataclass(frozen=True)
class Services:
    ingestion: IngestionService
    normalization: NormalizationService
    chunking: ChunkingService
    embedding: EmbeddingService
    indexing: IndexingService
    lexical: LexicalIndexService


def build_files(
    services: Services, files: Iterable[Path], model: str | None = None
) -> list[FileBuild]:
    builds = []
    for path in files:
        stages: dict[str, str] = {}
        document = _build(services, path, model, stages)
        builds.append(FileBuild(path=str(path), document_id=str(document), stages=stages))
    return builds


def _build(services: Services, path: Path, model: str | None, stages: dict[str, str]) -> UUID:
    ingested = services.ingestion.ingest_file(path)
    stages["ingestion"] = ingested.outcome
    normalized = services.normalization.normalize(ingested.document_id)
    stages["normalization"] = normalized.outcome
    if normalized.normalization_id is None:
        return ingested.document_id
    chunked = services.chunking.chunk(normalized.normalization_id)
    stages["chunking"] = chunked.outcome
    if chunked.chunk_set_id is None:
        return ingested.document_id
    stages["lexical_indexing"] = services.lexical.index(chunked.chunk_set_id).outcome
    embedded = services.embedding.embed(chunked.chunk_set_id, model)
    stages["embedding"] = embedded.outcome
    if embedded.embedding_set_id is not None:
        stages["indexing"] = services.indexing.index(embedded.embedding_set_id).outcome
    return ingested.document_id
