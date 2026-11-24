"""HTML text extraction that keeps block structure and drops non-content elements."""

import codecs
import re
import warnings
from typing import Any

from bs4 import BeautifulSoup, MarkupResemblesLocatorWarning
from bs4.dammit import EncodingDetector
from bs4.element import CData, NavigableString, PageElement, PreformattedString, Tag

from ragforge.processing.parsers.base import ParsedDocument, Parser, Segment
from ragforge.processing.parsers.text import DecodedText, byte_order_mark, decode_text

# Elements that are never rendered as document text, plus navigation chrome.
REMOVED_ELEMENTS = frozenset(
    {
        "head",
        "script",
        "style",
        "noscript",
        "template",
        "svg",
        "canvas",
        "iframe",
        "object",
        "embed",
        "nav",
        "footer",
        "button",
        "select",
    }
)
BLOCK_ELEMENTS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "caption",
        "center",
        "details",
        "dialog",
        "div",
        "dl",
        "fieldset",
        "figcaption",
        "figure",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hgroup",
        "hr",
        "legend",
        "main",
        "p",
        "section",
        "summary",
        "table",
    }
)
LIST_ELEMENTS = frozenset({"ul", "ol", "menu"})
LINE_ELEMENTS = frozenset({"dt", "dd"})
CELL_ELEMENTS = frozenset({"td", "th"})
# Browsers treat these declared labels as Windows-1252 or UTF-8 (WHATWG Encoding).
DECLARED_ENCODING_ALIASES = {
    "ascii": "cp1252",
    "iso8859-1": "cp1252",
    "latin-1": "cp1252",
    "utf-16": "utf-8",
    "utf-16-le": "utf-8",
    "utf-16-be": "utf-8",
}
HTML_WHITESPACE = re.compile(r"[ \t\n\r\f]+")


class TextBuilder:
    """Accumulates rendered text; whitespace is collapsed outside preformatted runs.

    `breaks(n)` guarantees at least n trailing line feeds, so nested blocks do not
    stack blank lines. A `marker` (list bullet or cell separator) is held until
    content follows, so empty items vanish and a bullet stays on its item's line.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._newlines = 2  # the start of output is a paragraph boundary
        self._marker = ""

    def _emit(self, value: str) -> None:
        if self._marker:
            self._parts.append(self._marker)
            self._marker = ""
        self._parts.append(value)
        body = value.rstrip("\n")
        trailing = len(value) - len(body)
        self._newlines = trailing if body else self._newlines + trailing

    def text(self, value: str) -> None:
        value = HTML_WHITESPACE.sub(" ", value)
        if self._newlines or self._marker:
            value = value.lstrip(" ")
        if value:
            self._emit(value)

    def raw(self, value: str) -> None:
        if value:
            self._emit(value)

    def marker(self, value: str) -> None:
        self._marker = value

    def breaks(self, count: int) -> None:
        if self._newlines < count:
            self._parts.append("\n" * (count - self._newlines))
            self._newlines = count

    def result(self) -> str:
        return "".join(self._parts)


def _hidden(tag: Tag) -> bool:
    return tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).lower() == "true"


def _list_start(tag: Tag) -> int:
    try:
        return int(str(tag.get("start", "1")))
    except ValueError:
        return 1


def html_to_text(root: Tag) -> str:
    """Render a parsed tree to text. Iterative, so deep nesting cannot exhaust the stack."""

    out = TextBuilder()
    lists: list[list[int]] = []  # [is_ordered, next_number] for each open list
    rows: list[int] = []  # cells emitted in each open table row
    preformatted = 0
    stack: list[tuple[PageElement, bool]] = [(root, False)]
    while stack:
        node, leaving = stack.pop()
        if isinstance(node, NavigableString):
            if isinstance(node, PreformattedString) and not isinstance(node, CData):
                continue  # comments, doctypes, and processing instructions
            if preformatted:
                out.raw(str(node))
            else:
                out.text(str(node))
            continue
        if not isinstance(node, Tag):
            continue
        name = node.name
        if leaving:
            if name == "pre":
                preformatted -= 1
                out.breaks(2)
            elif name in LIST_ELEMENTS:
                lists.pop()
                out.breaks(1 if lists else 2)
            elif name == "tr":
                rows.pop()
                out.breaks(1)
            elif name in BLOCK_ELEMENTS:
                out.breaks(2)
            continue
        if name in REMOVED_ELEMENTS or _hidden(node):
            continue
        if name == "br":
            out.breaks(1)
        elif name == "pre":
            out.breaks(2)
            preformatted += 1
        elif name in LIST_ELEMENTS:
            out.breaks(1 if lists else 2)
            lists.append([int(name == "ol"), _list_start(node)])
        elif name == "li":
            out.breaks(1)
            ordered, number = lists[-1] if lists else (0, 1)
            if lists and ordered:
                lists[-1][1] += 1
            out.marker("  " * max(len(lists) - 1, 0) + (f"{number}. " if ordered else "- "))
        elif name == "tr":
            out.breaks(1)
            rows.append(0)
        elif name in CELL_ELEMENTS and rows:
            if rows[-1]:
                out.marker(" | ")
            rows[-1] += 1
        elif name in LINE_ELEMENTS:
            out.breaks(1)
        elif name in BLOCK_ELEMENTS:
            out.breaks(2)
        stack.append((node, True))
        stack.extend((child, False) for child in reversed(node.contents))
    return out.result()


def parse_html(markup: str) -> BeautifulSoup:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MarkupResemblesLocatorWarning)
        return BeautifulSoup(markup, "lxml")


def html_fragment_to_text(markup: str) -> str:
    soup = parse_html(markup)
    return html_to_text(soup.body or soup)


def decode_html(data: bytes) -> DecodedText:
    """Byte-order mark, then the document's declared charset, then the text policy."""

    if byte_order_mark(data):
        return decode_text(data)
    declared = EncodingDetector.find_declared_encoding(data, is_html=True)
    if declared is None:
        return decode_text(data)
    try:
        encoding = codecs.lookup(declared).name
    except LookupError:
        decoded = decode_text(data)
        notice = f"ignored unknown declared encoding {declared[:40]!r}"
        return DecodedText(decoded.text, decoded.encoding, (notice, *decoded.warnings))
    encoding = DECLARED_ENCODING_ALIASES.get(encoding, encoding)
    try:
        return DecodedText(data.decode(encoding), encoding)
    except UnicodeDecodeError:
        return DecodedText(
            data.decode(encoding, errors="replace"),
            encoding,
            (f"content is not valid {encoding} as declared; invalid bytes were replaced",),
        )


def _meta(soup: BeautifulSoup, name: str) -> str | None:
    for tag in soup.find_all("meta"):
        if str(tag.get("name", "")).lower() == name and tag.get("content"):
            return str(tag["content"])
    return None


def _language(soup: BeautifulSoup) -> str | None:
    if isinstance(soup.html, Tag):
        for attribute in ("lang", "xml:lang"):
            if value := soup.html.get(attribute):
                return str(value)
    for tag in soup.find_all("meta"):
        if str(tag.get("http-equiv", "")).lower() == "content-language" and tag.get("content"):
            return str(tag["content"])
    return None


class HtmlParser(Parser):
    name = "html"
    version = 1
    mime_types = frozenset({"text/html"})

    def _parse(self, data: bytes) -> ParsedDocument:
        decoded = decode_html(data)
        soup = parse_html(decoded.text)
        title = soup.title.get_text(" ") if soup.title else None
        if not (title and title.strip()):
            heading = soup.find("h1")
            title = heading.get_text(" ") if isinstance(heading, Tag) else None
        metadata: dict[str, Any] = {"format": "html", "encoding": decoded.encoding}
        for key in ("description", "author"):
            if value := _meta(soup, key):
                metadata[key] = value
        if keywords := _meta(soup, "keywords"):
            metadata["keywords"] = keywords.split(",")
        return ParsedDocument(
            segments=(Segment(html_to_text(soup.body or soup)),),
            title=title,
            language=_language(soup),
            metadata=metadata,
            warnings=decoded.warnings,
        )
