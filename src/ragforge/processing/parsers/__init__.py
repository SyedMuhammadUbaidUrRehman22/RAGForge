"""Versioned document parsers and the default parser registry."""

from ragforge.processing.parsers.base import (
    ParsedDocument,
    ParseError,
    Parser,
    ParserInfo,
    ParserRegistry,
    Segment,
)
from ragforge.processing.parsers.html import HtmlParser
from ragforge.processing.parsers.markdown import MarkdownParser
from ragforge.processing.parsers.pdf import PdfParser
from ragforge.processing.parsers.text import TextParser


def default_registry() -> ParserRegistry:
    """Version-one adapters. `text@1` can also explicitly reprocess Markdown as plain text."""

    registry = ParserRegistry()
    registry.register(TextParser(), default_for=("text/plain",))
    registry.register(MarkdownParser(), default_for=("text/markdown",))
    registry.register(HtmlParser(), default_for=("text/html",))
    registry.register(PdfParser(), default_for=("application/pdf",))
    return registry


__all__ = [
    "HtmlParser",
    "MarkdownParser",
    "ParseError",
    "ParsedDocument",
    "Parser",
    "ParserInfo",
    "ParserRegistry",
    "PdfParser",
    "Segment",
    "TextParser",
    "default_registry",
]
