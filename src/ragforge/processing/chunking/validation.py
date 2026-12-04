"""Data-quality rules for chunk sets.

Together the rules prove that a chunk set is a faithful, ordered, bounded view
of its Silver input: every chunk is a non-empty exact slice without surrounding
whitespace, chunks are strictly ordered, nothing but whitespace is left out,
token counts and overlaps respect the configuration, and the input's identity
derives from its version and normalization fingerprint. A correct chunker never
violates them; a violation quarantines the input under that configuration.
"""

import hashlib
import re
from dataclasses import dataclass

from ragforge.domain.contracts import Violation
from ragforge.domain.identity import normalization_id, version_id
from ragforge.processing.chunking.chunk_sets import ChunkSetCandidate
from ragforge.processing.validation import Rule, RuleSet

_WHITESPACE = re.compile(r"\s*")


def _violation(rule: str, message: str, offending: list[int]) -> Violation | None:
    if not offending:
        return None
    return Violation(
        rule=rule,
        message=message,
        details={"first_chunk_index": offending[0], "chunks": len(offending)},
    )


@dataclass(frozen=True)
class InputIdentity(Rule[ChunkSetCandidate]):
    """The Silver input belongs to the version and configuration its IDs claim."""

    name = "input_identity"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        d = candidate.document
        try:
            expected_version = version_id(d.document_id, d.content_sha256)
            expected_normalization = normalization_id(d.version_id, d.fingerprint)
        except ValueError:
            return Violation(rule=self.name, message="input digests are not valid SHA-256 values")
        if (
            d.version_id == expected_version
            and d.normalization_id == expected_normalization
            and hashlib.sha256(d.text.encode()).hexdigest() == d.text_sha256
        ):
            return None
        return Violation(
            rule=self.name,
            message="normalized input does not match its version, fingerprint, or text digest",
            details={"normalization_id": str(d.normalization_id)},
        )


@dataclass(frozen=True)
class NonEmptyChunks(Rule[ChunkSetCandidate]):
    name = "non_empty"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        if not candidate.spans:
            return Violation(rule=self.name, message="chunking produced no chunks")
        empty = [i for i, span in enumerate(candidate.spans) if not candidate.text(span).strip()]
        return _violation(self.name, "chunks contain only whitespace", empty)


@dataclass(frozen=True)
class Offsets(Rule[ChunkSetCandidate]):
    """Offsets lie within the text and the slice has no surrounding whitespace."""

    name = "offsets"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        text = candidate.document.text
        bad = [
            i
            for i, span in enumerate(candidate.spans)
            if not 0 <= span.start_offset < span.end_offset <= len(text)
            or text[span.start_offset].isspace()
            or text[span.end_offset - 1].isspace()
        ]
        return _violation(self.name, "chunk offsets do not delimit a trimmed slice", bad)


@dataclass(frozen=True)
class Ordering(Rule[ChunkSetCandidate]):
    """Chunk starts and ends strictly increase, so each index names one distinct chunk."""

    name = "ordering"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        spans = candidate.spans
        bad = [
            i
            for i in range(1, len(spans))
            if spans[i].start_offset <= spans[i - 1].start_offset
            or spans[i].end_offset <= spans[i - 1].end_offset
            or spans[i].first_token <= spans[i - 1].first_token
        ]
        return _violation(self.name, "chunks are not in strictly increasing order", bad)


@dataclass(frozen=True)
class Coverage(Rule[ChunkSetCandidate]):
    """Only whitespace lies outside every chunk: no content is lost."""

    name = "coverage"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        text = candidate.document.text
        covered, bad = 0, []
        for i, span in enumerate(candidate.spans):
            if span.start_offset > covered and not _WHITESPACE.fullmatch(
                text, covered, span.start_offset
            ):
                bad.append(i)
            covered = max(covered, span.end_offset)
        if not _WHITESPACE.fullmatch(text, covered):
            bad.append(len(candidate.spans))
        return _violation(self.name, "text outside every chunk is not whitespace", bad)


@dataclass(frozen=True)
class TokenBounds(Rule[ChunkSetCandidate]):
    """Each recorded token count is the tokenizer's count and within chunk_size."""

    name = "token_bounds"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        size, count = candidate.parameters.chunk_size, candidate.tokenizer.count
        bad = [
            i
            for i, span in enumerate(candidate.spans)
            if not 0 < span.token_count <= size or count(candidate.text(span)) != span.token_count
        ]
        return _violation(self.name, f"chunk token counts are wrong or exceed {size}", bad)


@dataclass(frozen=True)
class OverlapBounds(Rule[ChunkSetCandidate]):
    """Consecutive chunks share at most `overlap` tokens."""

    name = "overlap_bounds"

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        text, overlap = candidate.document.text, candidate.parameters.overlap
        spans, count = candidate.spans, candidate.tokenizer.count
        bad = [
            i
            for i in range(1, len(spans))
            if spans[i].start_offset < spans[i - 1].end_offset
            and count(text[spans[i].start_offset : spans[i - 1].end_offset]) > overlap
        ]
        return _violation(self.name, f"consecutive chunks share more than {overlap} tokens", bad)


DEFAULT_CHUNK_RULES: RuleSet[ChunkSetCandidate] = RuleSet(
    (
        InputIdentity(),
        NonEmptyChunks(),
        Offsets(),
        Ordering(),
        Coverage(),
        TokenBounds(),
        OverlapBounds(),
    )
)
