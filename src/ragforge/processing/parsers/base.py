"""Parser interface, parse results, and a version-aware parser registry.

Parsers are pure functions of document bytes. They extract text and declared
metadata; canonicalization belongs to `ragforge.processing.normalization`.
A parser's `version` must be bumped whenever its output for some input changes;
the golden-file tests exist to catch unversioned behavior changes.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pydantic import BaseModel


class ParseError(Exception):
    """Deterministic failure to parse content; the document is quarantined."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Segment:
    """A run of extracted text. Labeled segments (such as pages) become source spans."""

    text: str
    kind: str = "body"
    label: str | None = None


@dataclass(frozen=True)
class ParsedDocument:
    segments: tuple[Segment, ...]
    title: str | None = None
    language: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


class Parser(ABC):
    name: ClassVar[str]
    version: ClassVar[int]
    mime_types: ClassVar[frozenset[str]]

    @property
    def parser_version(self) -> str:
        return f"{self.name}@{self.version}"

    def parse(self, data: bytes) -> ParsedDocument:
        try:
            return self._parse(data)
        except (ParseError, MemoryError):
            raise
        except Exception as error:
            # Parsing has no I/O, so an unexpected exception is a deterministic
            # property of these bytes and this parser version.
            raise ParseError(
                "parser_error",
                f"{self.parser_version} could not parse the content ({type(error).__name__})",
            ) from error

    @abstractmethod
    def _parse(self, data: bytes) -> ParsedDocument: ...


class ParserInfo(BaseModel):
    parser: str
    name: str
    version: int
    mime_types: list[str]
    default_for: list[str]


class ParserRegistry:
    def __init__(self) -> None:
        self._parsers: dict[str, Parser] = {}
        self._defaults: dict[str, str] = {}

    def register(self, parser: Parser, *, default_for: Iterable[str] = ()) -> None:
        key = parser.parser_version
        if key in self._parsers:
            raise ValueError(f"parser {key} is already registered")
        defaults = set(default_for)
        if unsupported := defaults - parser.mime_types:
            raise ValueError(f"parser {key} does not support {sorted(unsupported)}")
        self._parsers[key] = parser
        for mime_type in defaults:
            self._defaults[mime_type] = key

    def resolve(self, mime_type: str, selector: str | None = None) -> Parser:
        """Select the default parser for a MIME type, `name` (latest), or `name@version`."""

        if selector is None:
            key = self._defaults.get(mime_type)
            if key is None:
                raise ValueError(f"no default parser for {mime_type}")
        elif "@" in selector:
            key = selector
        else:
            versions = [p for p in self._parsers.values() if p.name == selector]
            if not versions:
                raise ValueError(f"unknown parser {selector}")
            key = max(versions, key=lambda p: p.version).parser_version
        parser = self._parsers.get(key)
        if parser is None:
            raise ValueError(f"unknown parser {selector}")
        if mime_type not in parser.mime_types:
            raise ValueError(f"parser {key} does not support {mime_type}")
        return parser

    def describe(self) -> list[ParserInfo]:
        return [
            ParserInfo(
                parser=key,
                name=parser.name,
                version=parser.version,
                mime_types=sorted(parser.mime_types),
                default_for=sorted(m for m, default in self._defaults.items() if default == key),
            )
            for key, parser in sorted(self._parsers.items())
        ]
