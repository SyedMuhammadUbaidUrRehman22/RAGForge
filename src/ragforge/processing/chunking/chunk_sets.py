"""Silver-to-Gold chunking as a pure function.

`chunk_document` turns one `NormalizedDocument` and one configuration into the
same chunks, IDs, and digest every time, or into the same violations. Storage
and run bookkeeping live in `ragforge.processing.chunking.service`.
"""

import hashlib
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import orjson

from ragforge.domain.contracts import Chunk, NormalizedDocument, Violation
from ragforge.domain.identity import chunk_id, chunk_set_id, configuration_fingerprint
from ragforge.processing.chunking.chunkers import Chunker, ChunkingParameters, ChunkSpan
from ragforge.processing.chunking.tokenizers import Tokenizer
from ragforge.processing.normalization import Rejection
from ragforge.processing.validation import RuleSet

SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class ChunkSetCandidate:
    """Chunk spans of one document before validation."""

    document: NormalizedDocument
    spans: tuple[ChunkSpan, ...]
    parameters: ChunkingParameters
    tokenizer: Tokenizer

    def text(self, span: ChunkSpan) -> str:
        return self.document.text[span.start_offset : span.end_offset]


@dataclass(frozen=True)
class ChunkSet:
    chunk_set_id: UUID
    fingerprint: str
    configuration: dict[str, Any]
    chunker_version: str
    tokenizer_version: str
    parameters: ChunkingParameters
    chunks: tuple[Chunk, ...]
    chunks_sha256: str

    @property
    def token_count(self) -> int:
        return sum(chunk.token_count for chunk in self.chunks)


def chunking_configuration(
    chunker: Chunker,
    tokenizer: Tokenizer,
    parameters: ChunkingParameters,
    rules: RuleSet[ChunkSetCandidate],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "chunker": chunker.chunker_version,
        "tokenizer": tokenizer.tokenizer_version,
        "chunk_size": parameters.chunk_size,
        "overlap": parameters.overlap,
        "rules": rules.configuration(),
    }


def chunks_digest(chunks: tuple[Chunk, ...]) -> str:
    """SHA-256 of the chunks as canonical sorted-key JSON, in order."""

    payload = [chunk.model_dump(mode="json") for chunk in chunks]
    return hashlib.sha256(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)).hexdigest()


def chunk_document(
    document: NormalizedDocument,
    chunker: Chunker,
    tokenizer: Tokenizer,
    parameters: ChunkingParameters,
    rules: RuleSet[ChunkSetCandidate],
) -> ChunkSet | Rejection:
    configuration = chunking_configuration(chunker, tokenizer, parameters, rules)
    fingerprint = configuration_fingerprint(configuration)
    try:
        spans = tuple(chunker.split(document.text, tokenizer, parameters))
    except MemoryError:
        raise
    except Exception as error:
        # Chunking has no I/O: an unexpected error is deterministic for this input.
        violation = Violation(
            rule="chunk",
            message=f"{chunker.chunker_version} could not chunk the text ({type(error).__name__})",
            details={"code": "chunker_error", "chunker": chunker.chunker_version},
        )
        return Rejection((violation,), fingerprint)
    candidate = ChunkSetCandidate(document, spans, parameters, tokenizer)
    if violations := rules.check(candidate):
        return Rejection(tuple(violations), fingerprint)
    set_id = chunk_set_id(document.normalization_id, fingerprint)
    built: list[Chunk] = []
    for index, span in enumerate(spans):
        text = candidate.text(span)
        built.append(
            Chunk(
                chunk_id=chunk_id(set_id, index),
                chunk_set_id=set_id,
                normalization_id=document.normalization_id,
                document_id=document.document_id,
                version_id=document.version_id,
                chunk_index=index,
                text=text,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                token_count=span.token_count,
                start_offset=span.start_offset,
                end_offset=span.end_offset,
                fingerprint=fingerprint,
            )
        )
    chunks = tuple(built)
    return ChunkSet(
        chunk_set_id=set_id,
        fingerprint=fingerprint,
        configuration=configuration,
        chunker_version=chunker.chunker_version,
        tokenizer_version=tokenizer.tokenizer_version,
        parameters=parameters,
        chunks=chunks,
        chunks_sha256=chunks_digest(chunks),
    )
