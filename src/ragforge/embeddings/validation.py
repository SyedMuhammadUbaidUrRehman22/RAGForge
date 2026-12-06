"""Data-quality rules for embedding inputs and vectors.

Input rules run before any vector is generated: a chunk longer than the model's
input limit would be silently truncated, so its chunk set is quarantined instead.
Vector rules run on every vector of a set, including vectors reused from the
cache, before anything is persisted. Rule names and parameters are part of the
embedding fingerprint.
"""

import math
from dataclasses import dataclass

from ragforge.domain.contracts import Chunk, Violation
from ragforge.embeddings.models import EmbeddingModel
from ragforge.embeddings.vectors import FLOAT32_MAX
from ragforge.processing.validation import Rule, RuleSet


@dataclass(frozen=True)
class EmbeddingInput:
    model: EmbeddingModel
    chunks: tuple[Chunk, ...]


@dataclass(frozen=True)
class EmbeddingCandidate:
    """Exactly one vector per chunk, in chunk order."""

    model: EmbeddingModel
    chunks: tuple[Chunk, ...]
    vectors: tuple[tuple[float, ...], ...]


def _violation(
    rule: str, message: str, offending: list[int], **details: int | float
) -> Violation | None:
    if not offending:
        return None
    return Violation(
        rule=rule,
        message=message,
        details={"first_chunk_index": offending[0], "chunks": len(offending), **details},
    )


def _finite(vector: tuple[float, ...]) -> bool:
    return all(math.isfinite(value) and abs(value) <= FLOAT32_MAX for value in vector)


@dataclass(frozen=True)
class InputTokens(Rule[EmbeddingInput]):
    """Every chunk fits the model's input limit, measured by the model's own tokenizer."""

    name = "input_tokens"

    def check(self, candidate: EmbeddingInput) -> Violation | None:
        limit = candidate.model.max_input_tokens
        if limit is None:
            return None
        counts = [candidate.model.count_tokens(chunk.text) for chunk in candidate.chunks]
        over = [
            chunk.chunk_index
            for chunk, n in zip(candidate.chunks, counts, strict=True)
            if n > limit
        ]
        return _violation(
            self.name,
            f"chunks exceed the {limit}-token input limit of {candidate.model.model} "
            "and would be truncated",
            over,
            max_tokens=max(counts, default=0),
            limit=limit,
        )


@dataclass(frozen=True)
class Dimension(Rule[EmbeddingCandidate]):
    name = "dimension"

    def check(self, candidate: EmbeddingCandidate) -> Violation | None:
        expected = candidate.model.dimension
        bad = [
            chunk.chunk_index
            for chunk, vector in zip(candidate.chunks, candidate.vectors, strict=False)
            if len(vector) != expected
        ]
        return _violation(
            self.name, f"vectors do not have {expected} dimensions", bad, expected=expected
        )


@dataclass(frozen=True)
class FiniteValues(Rule[EmbeddingCandidate]):
    """No NaN or infinity, and every value fits in float32."""

    name = "finite"

    def check(self, candidate: EmbeddingCandidate) -> Violation | None:
        bad = [
            chunk.chunk_index
            for chunk, vector in zip(candidate.chunks, candidate.vectors, strict=False)
            if not _finite(vector)
        ]
        return _violation(self.name, "vectors contain NaN or infinite values", bad)


@dataclass(frozen=True)
class Norm(Rule[EmbeddingCandidate]):
    """Vectors are non-zero, and unit length within `tolerance` when the model normalizes."""

    name = "norm"
    tolerance: float = 1e-3

    def check(self, candidate: EmbeddingCandidate) -> Violation | None:
        unit = candidate.model.normalized
        bad: list[int] = []
        for chunk, vector in zip(candidate.chunks, candidate.vectors, strict=False):
            if not _finite(vector):
                continue  # reported by `finite`
            length = math.sqrt(math.fsum(value * value for value in vector))
            if length == 0.0 or (unit and abs(length - 1.0) > self.tolerance):
                bad.append(chunk.chunk_index)
        message = "vectors are zero or not unit length" if unit else "vectors are zero"
        return _violation(self.name, message, bad)


DEFAULT_INPUT_RULES: RuleSet[EmbeddingInput] = RuleSet((InputTokens(),))
DEFAULT_VECTOR_RULES: RuleSet[EmbeddingCandidate] = RuleSet((Dimension(), FiniteValues(), Norm()))
