"""PDF text extraction with pypdf; each page becomes a labeled segment."""

import re
from io import BytesIO
from typing import Any

from pypdf import DocumentInformation, PasswordType, PdfReader

from ragforge.processing.parsers.base import ParsedDocument, ParseError, Parser, Segment

KEYWORD_SEPARATORS = re.compile(r"[,;]")


def _date(info: DocumentInformation, attribute: str) -> str | None:
    try:
        value = getattr(info, attribute)
    except Exception:  # malformed PDF date strings are not fatal
        return None
    return value.isoformat() if value is not None else None


class PdfParser(Parser):
    name = "pdf"
    version = 1
    mime_types = frozenset({"application/pdf"})

    def _parse(self, data: bytes) -> ParsedDocument:
        try:
            reader = PdfReader(BytesIO(data), strict=False)
            encrypted = reader.is_encrypted
        except Exception as error:
            raise ParseError(
                "malformed_pdf", f"content is not a readable PDF ({type(error).__name__})"
            ) from error
        if encrypted:
            try:
                decrypted = reader.decrypt("")
            except Exception as error:
                raise ParseError("encrypted_pdf", "PDF encryption is not supported") from error
            if decrypted == PasswordType.NOT_DECRYPTED:
                raise ParseError("encrypted_pdf", "PDF is encrypted and requires a password")
        try:
            pages = [page.extract_text() or "" for page in reader.pages]
            info = reader.metadata
            language = reader.root_object.get("/Lang")
        except Exception as error:
            raise ParseError(
                "malformed_pdf", f"PDF structure could not be read ({type(error).__name__})"
            ) from error

        metadata: dict[str, Any] = {"format": "pdf", "page_count": len(pages)}
        title = None
        if info is not None:
            title = info.title
            if info.author:
                metadata["author"] = info.author
            if info.subject:
                metadata["description"] = info.subject
            if info.keywords:
                metadata["keywords"] = KEYWORD_SEPARATORS.split(info.keywords)
            for key, attribute in (("created", "creation_date"), ("modified", "modification_date")):
                if value := _date(info, attribute):
                    metadata[key] = value
        warnings: tuple[str, ...] = ()
        blank = sum(1 for text in pages if not text.strip())
        if 0 < blank < len(pages):
            warnings = (f"{blank} of {len(pages)} pages have no extractable text",)
        return ParsedDocument(
            segments=tuple(
                Segment(text, kind="page", label=str(number))
                for number, text in enumerate(pages, start=1)
            ),
            title=title,
            language=str(language.get_object()) if language is not None else None,
            metadata=metadata,
            warnings=warnings,
        )
