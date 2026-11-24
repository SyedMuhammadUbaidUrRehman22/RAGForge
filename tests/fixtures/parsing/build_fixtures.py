"""Regenerate the byte-exact golden-file inputs in this directory.

Run from the repository root: `uv run python tests/fixtures/parsing/build_fixtures.py`.
Inputs are committed (see .gitattributes) so tests never depend on this script; it
documents how each byte sequence was produced. The encrypted PDF embeds a random
file ID, so regenerating it changes its bytes but not its expected outcome.
"""

from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).parent

ARTICLE_MD = """---
title: "RAGForge Field Guide"
lang: en-us
author: Data Platform Team
description: How documents move from Bronze to Silver.
tags: [ingestion, parsing]
---

# Field Guide

RAGForge turns *heterogeneous* documents into **retrieval-ready** text.
Wrapped source lines are joined into one paragraph.

## Supported formats

- Markdown with [links](https://example.com) and `inline code`
- HTML pages
  - nested items keep their indentation
- PDF reports

3. Ingest
4. Normalize

> Quarantine beats silent data loss.

```python
def fingerprint(config):
    return sha256(config)
```

| Stage | Output |
| ----- | ------ |
| Bronze | Original bytes |
| Silver | Normalized text |

<div align="center"><img src="logo.png" alt="logo"><p>Built with <b>care</b>.</p></div>

![Architecture diagram](diagram.png)

Line one with a hard break\x20\x20
line two.

---

Final paragraph with an ﬁ ligature and trailing spaces.\x20\x20\x20
"""

ARTICLE_HTML = """<!DOCTYPE html>
<html lang="en-gb">
<head>
  <meta charset="utf-8">
  <title>  Release   Notes &amp; Changes </title>
  <meta name="description" content="What changed in the latest release.">
  <meta name="keywords" content="release, changelog, release">
  <meta name="author" content="Docs Team">
  <style>body { color: red; }</style>
  <script>console.log("tracking");</script>
</head>
<body>
  <nav><a href="/">Home</a> | <a href="/docs">Docs</a></nav>
  <main>
    <h1>Release 2.0</h1>
    <p>This release adds <strong>parsers</strong>, <em>validation</em>,
       and quarantine.</p>
    <p hidden>Hidden text must not appear.</p>
    <ul>
      <li>Markdown support</li>
      <li>HTML support<ul><li>Boilerplate removal</li></ul></li>
    </ul>
    <ol><li>First</li><li>Second</li></ol>
    <table>
      <tr><th>Format</th><th>Parser</th></tr>
      <tr><td>PDF</td><td>pypdf</td></tr>
    </table>
    <pre>  indented   code
    keeps   indentation</pre>
    <p>Line one<br>Line two&nbsp;with&nbsp;non-breaking spaces</p>
    <!-- comments are dropped -->
    <div aria-hidden="true">Decorative</div>
    <noscript>Enable JavaScript</noscript>
  </main>
  <footer>Copyright 2026</footer>
</body>
</html>
"""


def _pdf_string(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return b"(" + escaped.encode("cp1252") + b")"


def build_pdf(pages: list[list[str]], info: dict[str, str], lang: str | None) -> bytes:
    """A minimal, valid PDF with WinAnsi Helvetica text, written by hand."""

    objects: list[bytes] = []
    page_ids = [4 + 2 * index for index in range(len(pages))]
    info_id = 4 + 2 * len(pages)
    catalog = b"<< /Type /Catalog /Pages 2 0 R"
    if lang:
        catalog += b" /Lang " + _pdf_string(lang)
    objects.append(catalog + b" >>")
    kids = b" ".join(b"%d 0 R" % page for page in page_ids)
    objects.append(b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages)))
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    )
    for page_id, lines in zip(page_ids, pages, strict=True):
        content = (
            b"BT /F1 12 Tf 16 TL 72 720 Td "
            + b" T* ".join(_pdf_string(line) + b" Tj" for line in lines)
            + b" ET"
            if lines
            else b""
        )
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (page_id + 1)
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content))
    entries = b" ".join(
        b"/" + key.encode() + b" " + _pdf_string(value) for key, value in info.items()
    )
    objects.append(b"<< " + entries + b" >>")
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(output)
    output += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    output += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    output += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\n" % (len(objects) + 1, info_id)
    output += b"startxref\n%d\n%%%%EOF\n" % xref
    return bytes(output)


def encrypt(pdf: bytes) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(BytesIO(pdf)))
    # RC4 needs no optional cryptography dependency to read.
    writer.encrypt(user_password="secret", owner_password="owner", algorithm="RC4-128")
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()


def main() -> None:
    report = build_pdf(
        [
            ["Quarterly Report", "Revenue grew by 12 percent.", "Café margins held steady."],
            [],
            ["Appendix", "Data is reported in euros."],
        ],
        {
            "Title": "Quarterly Report Q3",
            "Author": "RAGForge Fixtures",
            "Subject": "Synthetic financial summary",
            "Keywords": "finance; quarterly, finance",
            "CreationDate": "D:20260901120000Z",
        },
        lang="en-GB",
    )
    files = {
        "article.md": ARTICLE_MD.encode(),
        "heading-title.md": b"Setext Title\r\n============\r\n\r\nBody text with CRLF.\r\n",
        "mojibake.md": ("# Broken\n\n" + "caf� �� text " * 20 + "\n").encode(),
        "notes.txt": (
            "﻿Meeting notes\r\n\r\n\r\n\r\n"
            "Attendees:\tAlice, Bob​ and Carol   \r\n"
            "    - indented item kept\r\n"
            "\tTabbed item\r\n"
            "Café au lait costs €3.\x07\r\n"
            "co­operate and ﬂow\r\n"
            "\x0cNext page after a form feed.\r\n"
        ).encode(),
        "legacy-cp1252.txt": (
            "Le café de la gare propose un menu déjà célèbre.\n"
            "Ça coûte 5 €, c’est « très » abordable.\n"
            "Les élèves étudient la façade.\n"
        ).encode("cp1252"),
        "utf16.txt": "﻿Unicode text in UTF-16: Привет, 世界!\n".encode("utf-16-le"),
        "empty.txt": b"",
        "binary.txt": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01",
        "article.html": ARTICLE_HTML.encode(),
        "legacy-latin1.html": (
            '<html><head><meta charset="iso-8859-1"></head>'
            "<body><h1>Café pricing</h1><p>Espresso costs 2 €.</p></body></html>\n"
        ).encode("cp1252"),
        "boilerplate-only.html": (
            b"<html><body><nav>Home | Docs</nav><script>track()</script>"
            b"<footer>Copyright</footer></body></html>\n"
        ),
        "report.pdf": report,
        "scanned.pdf": build_pdf([[]], {"Title": "Scanned image"}, lang=None),
        "encrypted.pdf": encrypt(report),
        "corrupt.pdf": b"%PDF-1.4\nthis is not a PDF object graph\n",
    }
    for name, data in files.items():
        (HERE / name).write_bytes(data)


if __name__ == "__main__":
    main()
