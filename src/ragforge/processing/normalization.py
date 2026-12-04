"""Canonical Unicode, whitespace, title, language, and metadata normalization.

`normalize_document` is the pure Bronze-to-Silver function: the same bytes,
parser version, and rule configuration always produce the same artifact or the
same violations. Storage and run bookkeeping live in the service layer.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit
from uuid import UUID

import orjson

from ragforge.domain.contracts import NormalizedDocument, SourceSpan, Violation
from ragforge.domain.identity import configuration_fingerprint, normalization_id
from ragforge.processing.parsers import ParsedDocument, ParseError, Parser

if TYPE_CHECKING:
    from ragforge.processing.validation import RuleSet

SCHEMA_VERSION = "1"
NORMALIZER_VERSION = "1"
SEGMENT_SEPARATOR = "\n\n"
MAX_TITLE_CHARS = 512
INDENT_TAB = "    "

_TRANSLATION = str.maketrans(
    {
        # Line and page separators become line feeds.
        "\r": "\n",
        "\x0b": "\n",
        "\x0c": "\n",
        "\x85": "\n",
        " ": "\n",
        " ": "\n",
        # Typographic ligatures are presentation forms that defeat lexical search.
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "st",
        "ﬆ": "st",
        # Invisible characters with no meaning in extracted text. Joiners (ZWJ/ZWNJ)
        # and bidirectional marks are kept because they change rendering and meaning.
        "﻿": None,
        "​": None,
        "⁠": None,
        "­": None,
    }
)
_CONTROL = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f\ud800-\udfff]")
_HSPACE = r"[ \t   -   　]"
_TRAILING = re.compile(_HSPACE + r"+$", re.MULTILINE)
_INDENT = re.compile(r"^" + _HSPACE + r"+", re.MULTILINE)
_INTERIOR = re.compile(r"(?<=\S)" + _HSPACE + r"+")
_BLANK_LINES = re.compile(r"\n{3,}")
_LANGUAGE_TAG = re.compile(
    r"(?P<language>[a-z]{2,3})(?:-(?P<script>[a-z]{4}))?(?:-(?P<region>[a-z]{2}|[0-9]{3}))?"
    r"(?P<variants>(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*)"
)


def normalize_text(value: str) -> tuple[str, int]:
    """Return canonical text and the number of control characters removed.

    NFC composition; CR/CRLF and page/line separators to LF; control characters,
    BOMs, zero-width spaces, and soft hyphens removed; leading indentation kept
    (tabs expanded); interior horizontal whitespace collapsed; trailing whitespace
    stripped; runs of blank lines reduced to one; surrounding blank lines trimmed.
    """

    value = value.replace("\r\n", "\n").translate(_TRANSLATION)
    value, removed = _CONTROL.subn("", value)
    value = unicodedata.normalize("NFC", value)
    value = _TRAILING.sub("", value)
    value = _INDENT.sub(
        lambda match: re.sub(_HSPACE, " ", match[0].replace("\t", INDENT_TAB)), value
    )
    value = _INTERIOR.sub(" ", value)
    value = _BLANK_LINES.sub("\n\n", value)
    return value.strip("\n"), removed


def normalize_inline(value: str) -> str:
    """Canonical single-line text for titles and metadata values."""

    return " ".join(normalize_text(value)[0].split())


def normalize_title(value: str | None) -> str | None:
    title = normalize_inline(value)[:MAX_TITLE_CHARS].rstrip() if value else ""
    return title or None


def normalize_language(value: str | None) -> str | None:
    """Canonical BCP 47 casing (`en-us` to `en-US`). Raises ValueError for invalid tags."""

    if value is None:
        return None
    candidate = value.split(",")[0].strip().replace("_", "-").lower()
    if not candidate:
        return None
    match = _LANGUAGE_TAG.fullmatch(candidate)
    if match is None:
        raise ValueError(f"invalid language tag {normalize_inline(value)[:40]!r}")
    if match["language"] == "und":
        return None
    parts = [match["language"]]
    if match["script"]:
        parts.append(match["script"].title())
    if match["region"]:
        parts.append(match["region"].upper())
    tag = "-".join(parts)
    return tag + match["variants"]


def normalize_metadata(value: Any) -> Any:
    """JSON-safe, whitespace-normalized metadata; empty values are dropped."""

    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            normalized = normalize_metadata(item)
            if normalized not in (None, "", [], {}):
                result[str(key)] = normalized
        return result
    if isinstance(value, list | tuple):
        items = [normalize_metadata(item) for item in value]
        items = [item for item in items if item not in (None, "", [], {})]
        if all(isinstance(item, str) for item in items):
            return list(dict.fromkeys(items))
        return items
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    return normalize_inline(str(value))


def title_from_uri(source_uri: str) -> str:
    name = PurePosixPath(unquote(urlsplit(source_uri).path)).name
    return normalize_title(PurePosixPath(name).stem or name) or "untitled"


@dataclass(frozen=True)
class Provenance:
    """The immutable Bronze version a normalization reads."""

    document_id: UUID
    version_id: UUID
    source: str
    source_uri: str
    mime_type: str
    content_sha256: str


@dataclass(frozen=True)
class Candidate:
    """A normalized document before validation."""

    provenance: Provenance
    text: str
    title: str
    language: str | None
    metadata: dict[str, Any]
    warnings: tuple[str, ...]
    spans: tuple[SourceSpan, ...]


@dataclass(frozen=True)
class Rejection:
    violations: tuple[Violation, ...]
    fingerprint: str

    @property
    def reason(self) -> str:
        return "; ".join(violation.message for violation in self.violations)


def build_candidate(parsed: ParsedDocument, provenance: Provenance) -> Candidate:
    pieces: list[str] = []
    spans: list[SourceSpan] = []
    cursor = removed = 0
    for segment in parsed.segments:
        text, count = normalize_text(segment.text)
        removed += count
        if not text:
            continue
        if pieces:
            cursor += len(SEGMENT_SEPARATOR)
        start = cursor
        cursor += len(text)
        pieces.append(text)
        if segment.label is not None:
            spans.append(
                SourceSpan(
                    kind=segment.kind, label=segment.label, start_offset=start, end_offset=cursor
                )
            )
    warnings = list(parsed.warnings)
    if removed:
        warnings.append(f"removed {removed} control character{'' if removed == 1 else 's'}")
    metadata = normalize_metadata(parsed.metadata)
    title = normalize_title(parsed.title)
    metadata["title_source"] = "document" if title else "filename"
    try:
        language = normalize_language(parsed.language)
    except ValueError as error:
        language = None
        warnings.append(f"ignored {error}")
    if language:
        metadata["language_source"] = "declared"
    return Candidate(
        provenance=provenance,
        text=SEGMENT_SEPARATOR.join(pieces),
        title=title or title_from_uri(provenance.source_uri),
        language=language,
        metadata=metadata,
        warnings=tuple(warnings),
        spans=tuple(spans),
    )


def normalization_configuration(parser: Parser, rules: RuleSet[Candidate]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "normalizer_version": NORMALIZER_VERSION,
        "parser": parser.parser_version,
        "rules": rules.configuration(),
    }


def normalization_fingerprint(parser: Parser, rules: RuleSet[Candidate]) -> str:
    return configuration_fingerprint(normalization_configuration(parser, rules))


def normalize_document(
    data: bytes, provenance: Provenance, parser: Parser, rules: RuleSet[Candidate]
) -> NormalizedDocument | Rejection:
    fingerprint = normalization_fingerprint(parser, rules)
    try:
        parsed = parser.parse(data)
    except ParseError as error:
        violation = Violation(
            rule="parse",
            message=error.message,
            details={"code": error.code, "parser": parser.parser_version},
        )
        return Rejection((violation,), fingerprint)
    candidate = build_candidate(parsed, provenance)
    if violations := rules.check(candidate):
        return Rejection(tuple(violations), fingerprint)
    return NormalizedDocument(
        normalization_id=normalization_id(provenance.version_id, fingerprint),
        document_id=provenance.document_id,
        version_id=provenance.version_id,
        source=provenance.source,
        source_uri=provenance.source_uri,
        mime_type=provenance.mime_type,
        content_sha256=provenance.content_sha256,
        title=candidate.title,
        text=candidate.text,
        text_sha256=hashlib.sha256(candidate.text.encode()).hexdigest(),
        language=candidate.language,
        metadata=candidate.metadata,
        warnings=list(candidate.warnings),
        source_spans=list(candidate.spans),
        parser_version=parser.parser_version,
        schema_version=SCHEMA_VERSION,
        fingerprint=fingerprint,
    )


def serialize_artifact(document: NormalizedDocument) -> bytes:
    """Canonical bytes: sorted keys, so equal documents serialize identically."""

    return orjson.dumps(document.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS)
