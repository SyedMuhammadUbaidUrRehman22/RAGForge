"""Markdown text extraction through the CommonMark token stream."""

import re
from collections.abc import Sequence
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

from ragforge.processing.parsers.base import ParsedDocument, Parser, Segment
from ragforge.processing.parsers.html import TextBuilder, html_fragment_to_text
from ragforge.processing.parsers.text import decode_text

FRONT_MATTER = re.compile(
    r"\A---[ \t]*\n(?P<body>.*?)^(?:---|\.\.\.)[ \t]*$\n?", re.DOTALL | re.MULTILINE
)
# Only flat `key: value` lines are read. YAML is never evaluated, so tags, aliases,
# and nested structures in untrusted documents have no effect.
FRONT_MATTER_FIELD = re.compile(r"^(?P<key>[A-Za-z_][\w-]*)[ \t]*:[ \t]*(?P<value>.*?)[ \t]*$")
BLOCK_BREAKS = frozenset({"blockquote_open", "blockquote_close", "table_open", "table_close", "hr"})
MARKDOWN = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def split_front_matter(text: str) -> tuple[dict[str, str], str]:
    match = FRONT_MATTER.match(text)
    if match is None:
        return {}, text
    fields: dict[str, str] = {}
    for line in match["body"].splitlines():
        field = FRONT_MATTER_FIELD.match(line)
        if field is None or not field["value"]:
            continue
        value = field["value"]
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[field["key"]] = value
    return fields, text[match.end() :]


def _plain(children: Sequence[Token]) -> str:
    return "".join(
        " " if child.type in ("softbreak", "hardbreak") else child.content
        for child in children
        if child.type in ("text", "code_inline", "image", "softbreak", "hardbreak")
    )


def _inline(children: Sequence[Token], out: TextBuilder) -> None:
    for child in children:
        if child.type in ("text", "code_inline", "image"):  # an image contributes its alt text
            out.text(child.content)
        elif child.type == "softbreak":
            out.text(" ")
        elif child.type == "hardbreak":
            out.breaks(1)
        # Link, emphasis, and strikethrough markers and inline HTML tags carry no text.


def render_markdown(tokens: Sequence[Token]) -> tuple[str, str | None]:
    """Return rendered text and the first level-one heading."""

    out = TextBuilder()
    lists: list[list[int]] = []  # [is_ordered, next_number] for each open list
    rows: list[int] = []
    title: str | None = None
    capture_title = False
    for token in tokens:
        kind = token.type
        if kind in ("paragraph_open", "paragraph_close"):
            if not token.hidden:  # paragraphs in tight lists are hidden
                out.breaks(2)
        elif kind == "heading_open":
            out.breaks(2)
            capture_title = token.tag == "h1" and title is None
        elif kind == "heading_close":
            out.breaks(2)
            capture_title = False
        elif kind in ("bullet_list_open", "ordered_list_open"):
            out.breaks(1 if lists else 2)
            is_ordered = int(kind == "ordered_list_open")
            lists.append([is_ordered, int(str(token.attrGet("start") or 1))])
        elif kind in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
            out.breaks(1 if lists else 2)
        elif kind == "list_item_open":
            out.breaks(1)
            ordered, number = lists[-1]
            if ordered:
                lists[-1][1] += 1
            out.marker("  " * (len(lists) - 1) + (f"{number}. " if ordered else "- "))
        elif kind in BLOCK_BREAKS:
            out.breaks(2)
        elif kind == "tr_open":
            out.breaks(1)
            rows.append(0)
        elif kind == "tr_close":
            rows.pop()
            out.breaks(1)
        elif kind in ("th_open", "td_open"):
            if rows[-1]:
                out.marker(" | ")
            rows[-1] += 1
        elif kind in ("fence", "code_block"):
            out.breaks(2)
            out.raw(token.content)
            out.breaks(2)
        elif kind == "html_block":
            out.breaks(2)
            out.raw(html_fragment_to_text(token.content))
            out.breaks(2)
        elif kind == "inline":
            children = token.children or []
            _inline(children, out)
            if capture_title:
                title = _plain(children)
    return out.result(), title


class MarkdownParser(Parser):
    name = "markdown"
    version = 1
    mime_types = frozenset({"text/markdown"})

    def _parse(self, data: bytes) -> ParsedDocument:
        decoded = decode_text(data)
        source = decoded.text.replace("\r\n", "\n").replace("\r", "\n")
        front_matter, body = split_front_matter(source)
        text, heading = render_markdown(MARKDOWN.parse(body))
        metadata: dict[str, Any] = {"format": "markdown", "encoding": decoded.encoding}
        for key in ("description", "author"):
            if front_matter.get(key):
                metadata[key] = front_matter[key]
        if front_matter:
            metadata["front_matter"] = front_matter
        return ParsedDocument(
            segments=(Segment(text),),
            title=front_matter.get("title") or heading,
            language=front_matter.get("lang") or front_matter.get("language"),
            metadata=metadata,
            warnings=decoded.warnings,
        )
