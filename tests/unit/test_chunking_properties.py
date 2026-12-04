"""Property tests: chunk invariants hold for arbitrary text and configurations.

The invariants are asserted directly, independently of the validation rules,
and the rules are then checked to accept the same output.
"""

import hashlib
import re

from hypothesis import given, settings
from hypothesis import strategies as st

from ragforge.domain.contracts import NormalizedDocument
from ragforge.domain.identity import document_id, normalization_id, version_id
from ragforge.processing.chunking import (
    DEFAULT_CHUNK_RULES,
    DEFAULT_TOKENIZER,
    Chunker,
    ChunkingParameters,
    ChunkSet,
    ChunkSetCandidate,
    FixedTokenChunker,
    RecursiveChunker,
    SentenceChunker,
    chunk_document,
)


def normalized(text: str) -> NormalizedDocument:
    document = document_id("upload", "upload://local/property.txt")
    sha = hashlib.sha256(text.encode()).hexdigest()
    version, fingerprint = version_id(document, sha), "f" * 64
    return NormalizedDocument(
        normalization_id=normalization_id(version, fingerprint),
        document_id=document,
        version_id=version,
        source="upload",
        source_uri="upload://local/property.txt",
        mime_type="text/plain",
        content_sha256=sha,
        title="property",
        text=text,
        text_sha256=sha,
        parser_version="text@1",
        schema_version="1",
        fingerprint=fingerprint,
    )


CHUNKERS = [FixedTokenChunker(), SentenceChunker(), RecursiveChunker()]
FRAGMENTS = [
    "word",
    "Capital",
    "élan",
    "naïve",
    "über",
    "x" * 23,
    "3.14",
    "2026",
    "Dr.",
    "e.g.",
    "J.",
    "...",
    ".",
    "!",
    "?",
    "?!",
    '"',
    ")",
    ",",
    "-",
    "_",
    "我们",
    "公园。",
    "「句点」",
    "🚀",
    "‍",
    "́",
    " ",
    " ",
    " ",
    "  ",
    "\n",
    "\n\n",
    "\n \n",
    "\t",
    "1. ",
]
WHITESPACE = re.compile(r"\s")

texts = st.one_of(
    st.lists(st.sampled_from(FRAGMENTS), max_size=160).map("".join),
    st.text(max_size=300),
)


@st.composite
def parameters(draw: st.DrawFn) -> ChunkingParameters:
    size = draw(st.integers(8, 48))
    return ChunkingParameters(size, draw(st.integers(0, size // 2)))


@settings(max_examples=400, deadline=None)
@given(text=texts, chunker=st.sampled_from(CHUNKERS), params=parameters())
def test_chunks_reconstruct_cover_and_respect_bounds(
    text: str, chunker: Chunker, params: ChunkingParameters
) -> None:
    spans = chunker.split(text, DEFAULT_TOKENIZER, params)
    assert spans == chunker.split(text, DEFAULT_TOKENIZER, params)  # deterministic
    tokens = DEFAULT_TOKENIZER.tokenize(text)
    covered = [False] * len(text)
    for index, span in enumerate(spans):
        piece = text[span.start_offset : span.end_offset]
        assert piece and piece == piece.strip()  # an exact, trimmed slice
        assert (span.start_offset, span.end_offset) == (
            tokens.starts[span.first_token],
            tokens.ends[span.end_token - 1],
        )
        assert 0 < span.token_count <= params.chunk_size
        assert DEFAULT_TOKENIZER.count(piece) == span.token_count
        covered[span.start_offset : span.end_offset] = [True] * len(piece)
        if index:
            previous = spans[index - 1]
            assert previous.first_token < span.first_token
            assert previous.end_token < span.end_token
            assert max(0, previous.end_token - span.first_token) <= params.overlap
    # Nothing but whitespace is left out of every chunk.
    assert all(done or WHITESPACE.match(c) for c, done in zip(text, covered, strict=True))
    assert (not spans) == (len(tokens) == 0)


@settings(max_examples=200, deadline=None)
@given(text=texts, params=parameters())
def test_fixed_windows_are_exact(text: str, params: ChunkingParameters) -> None:
    spans = CHUNKERS[0].split(text, DEFAULT_TOKENIZER, params)
    assert all(span.token_count == params.chunk_size for span in spans[:-1])
    for previous, span in zip(spans, spans[1:], strict=False):
        assert previous.end_token - span.first_token == params.overlap
    if spans:
        assert spans[-1].end_token == len(DEFAULT_TOKENIZER.tokenize(text))


@settings(max_examples=200, deadline=None)
@given(
    text=st.text(alphabet=st.characters(exclude_categories=("Cs",)), min_size=1, max_size=300)
    | st.lists(st.sampled_from(FRAGMENTS), min_size=1, max_size=160).map("".join),
    chunker=st.sampled_from(CHUNKERS),
    params=parameters(),
)
def test_chunk_sets_pass_validation_and_are_reproducible(
    text: str, chunker: Chunker, params: ChunkingParameters
) -> None:
    document = normalized(text)
    result = chunk_document(document, chunker, DEFAULT_TOKENIZER, params, DEFAULT_CHUNK_RULES)
    if not text.strip():
        assert [v.rule for v in getattr(result, "violations", ())][:1] == ["non_empty"]
        return
    assert isinstance(result, ChunkSet), result
    spans = tuple(chunker.split(text, DEFAULT_TOKENIZER, params))
    candidate = ChunkSetCandidate(document, spans, params, DEFAULT_TOKENIZER)
    assert DEFAULT_CHUNK_RULES.check(candidate) == []
    again = chunk_document(document, chunker, DEFAULT_TOKENIZER, params, DEFAULT_CHUNK_RULES)
    assert again == result
    assert [c.chunk_id for c in result.chunks] == [c.chunk_id for c in again.chunks]
