"""Chunker benchmark: boundary quality, chunk counts, sizes, and runtime.

The corpus is parsed and normalized exactly as the pipeline does, without
storage, so a run is reproducible from files alone. Every metric except runtime
is deterministic for a fixed corpus and configuration.

Boundary quality classifies each chunk end inside a document (the document end
is excluded) by the strongest boundary there: paragraph, sentence, line, word
(a space), or mid-word (no whitespace). Starts are scored as the share of
chunks after the first that begin a sentence.
"""

import hashlib
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from ragforge.domain.identity import document_id, version_id
from ragforge.ingestion.service import MIME_TYPES
from ragforge.processing.chunking import (
    DEFAULT_TOKENIZER,
    Boundaries,
    Chunker,
    ChunkingParameters,
    Level,
    Tokenizer,
)
from ragforge.processing.normalization import Provenance, Rejection, normalize_document
from ragforge.processing.parsers import default_registry
from ragforge.processing.validation import DEFAULT_RULES

_END_CLASSES = {
    Level.PARAGRAPH: "paragraph",
    Level.SENTENCE: "sentence",
    Level.LINE: "line",
    Level.SPACE: "word",
    Level.TOKEN: "mid_word",
}


@dataclass(frozen=True)
class BenchmarkDocument:
    name: str
    text: str


class BoundaryShares(BaseModel):
    paragraph: float
    sentence: float
    line: float
    word: float
    mid_word: float


class ChunkerReport(BaseModel):
    chunker: str
    tokenizer: str
    chunk_size: int
    overlap: int
    documents: int
    document_tokens: int
    chunks: int
    mean_tokens: float
    min_tokens: int
    max_tokens: int
    fill: float  # mean tokens per chunk / chunk_size
    duplication: float  # extra tokens stored because of overlap, relative to the corpus
    internal_ends: int
    ends: BoundaryShares
    sentence_starts: float
    seconds: float  # best of the repeats, all documents
    tokens_per_second: float


def corpus_files(paths: Iterable[Path]) -> list[Path]:
    """Supported files, expanding directories recursively, in a stable order."""

    found: set[Path] = set()
    for path in paths:
        if path.is_dir():
            found.update(p for p in path.rglob("*") if p.is_file() and p.suffix in MIME_TYPES)
        elif path.suffix in MIME_TYPES:
            found.add(path)
        else:
            raise ValueError(f"unsupported benchmark input {path.name}")
    return sorted(found)


def load_corpus(paths: Iterable[Path]) -> tuple[list[BenchmarkDocument], list[str]]:
    """Normalize each file with its default parser; returns documents and rejected names."""

    registry = default_registry()
    documents: list[BenchmarkDocument] = []
    rejected: list[str] = []
    for path in corpus_files(paths):
        data = path.read_bytes()
        uri = path.resolve().as_uri()
        document = document_id("benchmark", uri)
        sha = hashlib.sha256(data).hexdigest()
        mime_type = MIME_TYPES[path.suffix]
        provenance = Provenance(
            document, version_id(document, sha), "benchmark", uri, mime_type, sha
        )
        result = normalize_document(data, provenance, registry.resolve(mime_type), DEFAULT_RULES)
        if isinstance(result, Rejection):
            rejected.append(path.name)
        else:
            documents.append(BenchmarkDocument(path.name, result.text))
    return documents, rejected


def benchmark(
    documents: Sequence[BenchmarkDocument],
    chunkers: Sequence[Chunker],
    parameters: ChunkingParameters,
    tokenizer: Tokenizer = DEFAULT_TOKENIZER,
    repeat: int = 3,
) -> list[ChunkerReport]:
    if not documents:
        raise ValueError("the benchmark corpus is empty")
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    return [_measure(documents, chunker, parameters, tokenizer, repeat) for chunker in chunkers]


def _measure(
    documents: Sequence[BenchmarkDocument],
    chunker: Chunker,
    parameters: ChunkingParameters,
    tokenizer: Tokenizer,
    repeat: int,
) -> ChunkerReport:
    best = float("inf")
    for _ in range(repeat):
        started = time.perf_counter()
        results = [chunker.split(d.text, tokenizer, parameters) for d in documents]
        best = min(best, time.perf_counter() - started)
    sizes: list[int] = []
    ends: Counter[str] = Counter()
    starts = sentence_starts = document_tokens = 0
    for document, spans in zip(documents, results, strict=True):
        tokens = tokenizer.tokenize(document.text)
        document_tokens += len(tokens)
        boundaries = Boundaries(document.text, tokens)
        sizes.extend(span.token_count for span in spans)
        for span in spans[:-1]:
            ends[_END_CLASSES[boundaries.strongest(span.end_token)]] += 1
        for span in spans[1:]:
            starts += 1
            sentence_starts += boundaries.is_boundary(Level.SENTENCE, span.first_token)
    internal = sum(ends.values())

    def share(count: int, total: int) -> float:
        return round(count / total, 4) if total else 0.0

    return ChunkerReport(
        chunker=chunker.chunker_version,
        tokenizer=tokenizer.tokenizer_version,
        chunk_size=parameters.chunk_size,
        overlap=parameters.overlap,
        documents=len(documents),
        document_tokens=document_tokens,
        chunks=len(sizes),
        mean_tokens=round(sum(sizes) / len(sizes), 2),
        min_tokens=min(sizes),
        max_tokens=max(sizes),
        fill=round(sum(sizes) / len(sizes) / parameters.chunk_size, 4),
        duplication=share(sum(sizes) - document_tokens, document_tokens),
        internal_ends=internal,
        ends=BoundaryShares(
            **{name: share(ends[name], internal) for name in _END_CLASSES.values()}
        ),
        sentence_starts=share(sentence_starts, starts),
        seconds=round(best, 6),
        tokens_per_second=round(document_tokens / best) if best > 0 else 0.0,
    )


def format_reports(reports: Sequence[ChunkerReport]) -> str:
    """A fixed-width table for terminals and the development log."""

    header = (
        f"{'chunker':<12} {'chunks':>6} {'mean':>6} {'min':>4} {'max':>4} {'fill':>5} "
        f"{'dup':>5} {'end:para':>8} {'end:sent':>8} {'end:mid':>7} {'start:sent':>10} "
        f"{'tok/s':>9}"
    )
    lines = [header, "-" * len(header)]
    for r in reports:
        sentence_ends = r.ends.paragraph + r.ends.sentence
        lines.append(
            f"{r.chunker:<12} {r.chunks:>6} {r.mean_tokens:>6.1f} {r.min_tokens:>4} "
            f"{r.max_tokens:>4} {r.fill:>5.2f} {r.duplication:>5.2f} {r.ends.paragraph:>8.1%} "
            f"{sentence_ends:>8.1%} {r.ends.mid_word:>7.1%} {r.sentence_starts:>10.1%} "
            f"{r.tokens_per_second:>9,.0f}"
        )
    return "\n".join(lines)
