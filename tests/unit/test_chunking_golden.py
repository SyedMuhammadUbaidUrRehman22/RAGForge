"""Golden files: exact chunk boundaries of every chunker on representative texts.

Each `<input>.txt` in tests/fixtures/chunking has `<input>.txt.golden.json`. The
inputs are normalized text (the chunker's input), not raw documents, so parser
changes never move these files. After an intentional chunker, sentence-detection,
or tokenizer change (which must bump that component's version), regenerate with
RAGFORGE_UPDATE_GOLDEN=1 and review the diff.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from ragforge.processing.chunking import DEFAULT_TOKENIZER, ChunkingParameters, default_registry

FIXTURES = Path(__file__).parents[1] / "fixtures" / "chunking"
INPUTS = sorted(FIXTURES.glob("*.txt"))
PARAMETERS = ChunkingParameters(chunk_size=24, overlap=6)


def summarize(path: Path) -> dict[str, Any]:
    text = path.read_text("utf-8")
    registry = default_registry()
    result: dict[str, Any] = {
        "tokenizer": DEFAULT_TOKENIZER.tokenizer_version,
        "tokens": DEFAULT_TOKENIZER.count(text),
        "chunk_size": PARAMETERS.chunk_size,
        "overlap": PARAMETERS.overlap,
    }
    for info in registry.describe():
        spans = registry.resolve(info.chunker).split(text, DEFAULT_TOKENIZER, PARAMETERS)
        result[info.chunker] = [
            {
                "offsets": [span.start_offset, span.end_offset],
                "tokens": span.token_count,
                "text": text[span.start_offset : span.end_offset],
            }
            for span in spans
        ]
    return result


def test_golden_inputs_exist() -> None:
    assert {path.stem for path in INPUTS} == {
        "cjk",
        "hard-wrapped",
        "long-runs",
        "prose",
        "structured",
    }


@pytest.mark.parametrize("path", INPUTS, ids=lambda path: path.name)
def test_golden_chunks(path: Path) -> None:
    golden = path.with_name(path.name + ".golden.json")
    actual = summarize(path)
    if os.getenv("RAGFORGE_UPDATE_GOLDEN"):
        golden.write_text(
            json.dumps(actual, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    assert actual == json.loads(golden.read_text("utf-8"))
