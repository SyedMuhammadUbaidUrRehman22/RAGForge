"""Golden files: every supported format, well-formed and malformed, end to end.

Each `<input>` in tests/fixtures/parsing has `<input>.golden.json`. After an
intentional parser change (which must bump that parser's version), regenerate
with RAGFORGE_UPDATE_GOLDEN=1 and review the diff.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from ragforge.domain.identity import document_id, version_id
from ragforge.ingestion.service import MIME_TYPES
from ragforge.processing.normalization import (
    Provenance,
    Rejection,
    normalize_document,
    normalize_text,
)
from ragforge.processing.parsers import default_registry
from ragforge.processing.validation import DEFAULT_RULES

FIXTURES = Path(__file__).parents[1] / "fixtures" / "parsing"
INPUTS = sorted(path for path in FIXTURES.iterdir() if path.suffix in MIME_TYPES)


def provenance(path: Path, data: bytes) -> Provenance:
    uri = f"file:///fixtures/{path.name}"
    document = document_id("filesystem", uri)
    sha = hashlib.sha256(data).hexdigest()
    return Provenance(
        document, version_id(document, sha), "filesystem", uri, MIME_TYPES[path.suffix], sha
    )


def summarize(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    source = provenance(path, data)
    parser = default_registry().resolve(source.mime_type)
    result = normalize_document(data, source, parser, DEFAULT_RULES)
    if isinstance(result, Rejection):
        return {
            "parser": parser.parser_version,
            "status": "quarantined",
            "violations": [violation.model_dump(mode="json") for violation in result.violations],
        }
    return {
        "parser": result.parser_version,
        "status": "accepted",
        "title": result.title,
        "language": result.language,
        "metadata": result.metadata,
        "warnings": result.warnings,
        "source_spans": [span.model_dump() for span in result.source_spans],
        "text_lines": result.text.split("\n"),
    }


def test_every_format_has_well_formed_and_malformed_cases() -> None:
    outcomes: dict[str, set[str]] = {}
    for path in INPUTS:
        golden = json.loads(path.with_name(path.name + ".golden.json").read_text("utf-8"))
        outcomes.setdefault(MIME_TYPES[path.suffix], set()).add(golden["status"])
    assert set(outcomes) == {"text/plain", "text/markdown", "text/html", "application/pdf"}
    assert all(statuses == {"accepted", "quarantined"} for statuses in outcomes.values())


@pytest.mark.parametrize("path", INPUTS, ids=lambda path: path.name)
def test_golden_output(path: Path) -> None:
    golden = path.with_name(path.name + ".golden.json")
    actual = summarize(path)
    if os.getenv("RAGFORGE_UPDATE_GOLDEN"):
        golden.write_text(
            json.dumps(actual, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    assert actual == json.loads(golden.read_text("utf-8"))


@pytest.mark.parametrize("path", INPUTS, ids=lambda path: path.name)
def test_spans_and_reruns_are_exact(path: Path) -> None:
    data = path.read_bytes()
    source = provenance(path, data)
    parser = default_registry().resolve(source.mime_type)
    first = normalize_document(data, source, parser, DEFAULT_RULES)
    assert normalize_document(data, source, parser, DEFAULT_RULES) == first
    if isinstance(first, Rejection):
        return
    # Each page span reconstructs exactly the normalized text of that page.
    parsed = parser.parse(data)
    pages = {s.label: normalize_text(s.text)[0] for s in parsed.segments if s.label}
    for span in first.source_spans:
        assert first.text[span.start_offset : span.end_offset] == pages[span.label]
