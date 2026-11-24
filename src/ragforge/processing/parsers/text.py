"""Text decoding policy and the plain-text parser."""

import codecs
from dataclasses import dataclass

import charset_normalizer

from ragforge.processing.parsers.base import ParsedDocument, ParseError, Parser, Segment

# UTF-32-LE's mark begins with UTF-16-LE's, so the longer marks are checked first.
BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)
# Single-byte detection is a guess. Windows-1252 is preferred whenever the detector
# finds it plausible, because detectors often rank a Baltic or Central European code
# page above it for Western European text.
PREFERRED_LEGACY_ENCODING = "cp1252"


@dataclass(frozen=True)
class DecodedText:
    text: str
    encoding: str
    warnings: tuple[str, ...] = ()


def byte_order_mark(data: bytes) -> tuple[bytes, str] | None:
    for mark, encoding in BYTE_ORDER_MARKS:
        if data.startswith(mark):
            return mark, encoding
    return None


def decode_with(data: bytes, encoding: str, reason: str) -> DecodedText:
    try:
        return DecodedText(data.decode(encoding), encoding)
    except UnicodeDecodeError as error:
        raise ParseError("invalid_encoding", f"content is not valid {encoding} {reason}") from error


def decode_text(data: bytes) -> DecodedText:
    """Decode by byte-order mark, then strict UTF-8, then flagged detection."""

    if marked := byte_order_mark(data):
        mark, encoding = marked
        return decode_with(data[len(mark) :], encoding, "despite its byte-order mark")
    if b"\x00" in data:
        raise ParseError("binary_content", "content contains NUL bytes")
    try:
        return DecodedText(data.decode("utf-8"), "utf-8")
    except UnicodeDecodeError:
        pass
    matches = charset_normalizer.from_bytes(data)
    best = matches.best()
    if best is None:
        raise ParseError(
            "invalid_encoding", "content is not UTF-8 and no text encoding could be detected"
        )
    candidates = {match.encoding for match in matches}
    encoding = (
        PREFERRED_LEGACY_ENCODING if PREFERRED_LEGACY_ENCODING in candidates else best.encoding
    )
    decoded = decode_with(data, encoding, "as detected")
    return DecodedText(
        decoded.text,
        encoding,
        (f"encoding was not declared and is not UTF-8; detected {encoding}",),
    )


class TextParser(Parser):
    name = "text"
    version = 1
    mime_types = frozenset({"text/plain", "text/markdown"})

    def _parse(self, data: bytes) -> ParsedDocument:
        decoded = decode_text(data)
        return ParsedDocument(
            segments=(Segment(decoded.text),),
            metadata={"format": "text", "encoding": decoded.encoding},
            warnings=decoded.warnings,
        )
