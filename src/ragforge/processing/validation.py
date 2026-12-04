"""Composable data-quality rules, and the rules for normalized documents.

Each rule's name and parameters are part of its stage's fingerprint, so changing
a threshold re-evaluates inputs under a new configuration instead of silently
reinterpreting existing records or quarantine decisions. `Rule` and `RuleSet`
are generic over the candidate a stage validates; chunk rules live in
`ragforge.processing.chunking.validation`.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

import orjson

from ragforge.domain.contracts import Violation
from ragforge.domain.identity import document_id, version_id
from ragforge.processing.normalization import Candidate

SOURCE_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")
ABSOLUTE_URI = re.compile(r"[a-z][a-z0-9+.-]*://\S+")


class Rule[CandidateT](ABC):
    name: ClassVar[str]

    @abstractmethod
    def check(self, candidate: CandidateT) -> Violation | None: ...

    def configuration(self) -> dict[str, Any]:
        return {"rule": self.name, **vars(self)}


@dataclass(frozen=True)
class IdentityMatches(Rule[Candidate]):
    """The version's IDs are the ones its source URI and content hash derive."""

    name = "identity"

    def check(self, candidate: Candidate) -> Violation | None:
        p = candidate.provenance
        try:
            expected_version = version_id(p.document_id, p.content_sha256)
        except ValueError:
            return Violation(rule=self.name, message="content hash is not a valid SHA-256")
        if (
            p.document_id == document_id(p.source, p.source_uri)
            and p.version_id == expected_version
        ):
            return None
        return Violation(
            rule=self.name,
            message="document or version ID does not match its source identity",
            details={"document_id": str(p.document_id), "version_id": str(p.version_id)},
        )


@dataclass(frozen=True)
class ValidSource(Rule[Candidate]):
    name = "valid_source"

    def check(self, candidate: Candidate) -> Violation | None:
        p = candidate.provenance
        if SOURCE_NAME.fullmatch(p.source) and ABSOLUTE_URI.fullmatch(p.source_uri):
            return None
        return Violation(rule=self.name, message="source name or source URI is invalid")


@dataclass(frozen=True)
class NonEmptyText(Rule[Candidate]):
    """Normalized text must contain letters or digits, not only whitespace or symbols."""

    name = "non_empty_text"
    min_alnum_chars: int = 1

    def check(self, candidate: Candidate) -> Violation | None:
        count = 0
        for character in candidate.text:
            if character.isalnum():
                count += 1
                if count >= self.min_alnum_chars:
                    return None
        message = (
            "document has no extractable text"
            if count == 0
            else f"document has {count} letters or digits; {self.min_alnum_chars} required"
        )
        return Violation(
            rule=self.name,
            message=message,
            details={"characters": len(candidate.text), "alphanumeric": count},
        )


@dataclass(frozen=True)
class ReplacementCharacters(Rule[Candidate]):
    """Too many U+FFFD characters indicate a decoding or extraction failure."""

    name = "replacement_characters"
    max_ratio: float = 0.01

    def check(self, candidate: Candidate) -> Violation | None:
        count = candidate.text.count("�")
        if not count:
            return None
        ratio = count / len(candidate.text)
        if ratio <= self.max_ratio:
            return None
        return Violation(
            rule=self.name,
            message=f"{ratio:.1%} of characters are U+FFFD replacement characters",
            details={"count": count, "ratio": round(ratio, 6), "max_ratio": self.max_ratio},
        )


@dataclass(frozen=True)
class MetadataSchema(Rule[Candidate]):
    """Metadata must be a JSON object with string keys and a bounded size."""

    name = "metadata_schema"
    max_bytes: int = 64 * 1024

    def check(self, candidate: Candidate) -> Violation | None:
        try:
            size = len(orjson.dumps(candidate.metadata))
        except TypeError as error:  # includes orjson.JSONEncodeError
            return Violation(
                rule=self.name,
                message="metadata is not JSON-serializable",
                details={"error": type(error).__name__},
            )
        if size <= self.max_bytes:
            return None
        return Violation(
            rule=self.name,
            message=f"metadata is {size} bytes; the limit is {self.max_bytes}",
            details={"bytes": size, "max_bytes": self.max_bytes},
        )


@dataclass(frozen=True)
class RuleSet[CandidateT]:
    rules: tuple[Rule[CandidateT], ...]

    def __post_init__(self) -> None:
        names = [rule.name for rule in self.rules]
        if len(names) != len(set(names)):
            raise ValueError("rule names in a rule set must be unique")

    def __add__(self, other: "RuleSet[CandidateT]") -> "RuleSet[CandidateT]":
        return RuleSet(self.rules + other.rules)

    def check(self, candidate: CandidateT) -> list[Violation]:
        return [v for rule in self.rules if (v := rule.check(candidate)) is not None]

    def configuration(self) -> list[dict[str, Any]]:
        return [rule.configuration() for rule in self.rules]


DEFAULT_RULES: RuleSet[Candidate] = RuleSet(
    (IdentityMatches(), ValidSource(), NonEmptyText(), ReplacementCharacters(), MetadataSchema())
)
