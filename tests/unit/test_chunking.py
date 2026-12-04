"""Tokenizer, boundaries, chunkers, registry, chunk sets, validation rules, and benchmark."""

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragforge.cli import app
from ragforge.domain.contracts import NormalizedDocument
from ragforge.domain.identity import (
    chunk_id,
    chunk_set_id,
    configuration_fingerprint,
    document_id,
    normalization_id,
    version_id,
)
from ragforge.evaluation.chunking import (
    BenchmarkDocument,
    benchmark,
    format_reports,
    load_corpus,
)
from ragforge.processing.chunking import (
    DEFAULT_CHUNK_RULES,
    DEFAULT_TOKENIZER,
    Boundaries,
    Chunker,
    ChunkerRegistry,
    ChunkingParameters,
    ChunkSet,
    ChunkSetCandidate,
    ChunkSpan,
    FixedTokenChunker,
    Level,
    RecursiveChunker,
    SentenceChunker,
    chunk_document,
    chunks_digest,
    default_registry,
)
from ragforge.processing.chunking.chunk_sets import chunking_configuration
from ragforge.processing.normalization import Rejection

FIXTURES = Path(__file__).parents[1] / "fixtures"
FIXED, SENTENCE, RECURSIVE = FixedTokenChunker(), SentenceChunker(), RecursiveChunker()


def normalized(text: str, uri: str = "upload://local/doc.txt") -> NormalizedDocument:
    document = document_id("upload", uri)
    sha = hashlib.sha256(text.encode()).hexdigest()
    version = version_id(document, sha)
    fingerprint = "f" * 64
    return NormalizedDocument(
        normalization_id=normalization_id(version, fingerprint),
        document_id=document,
        version_id=version,
        source="upload",
        source_uri=uri,
        mime_type="text/plain",
        content_sha256=sha,
        title="doc",
        text=text,
        text_sha256=sha,
        parser_version="text@1",
        schema_version="1",
        fingerprint=fingerprint,
    )


def tokens_of(text: str) -> list[str]:
    spans = DEFAULT_TOKENIZER.tokenize(text)
    return [text[a:b] for a, b in zip(spans.starts, spans.ends, strict=True)]


def texts(text: str, chunker: Chunker, size: int, overlap: int) -> list[str]:
    spans = chunker.split(text, DEFAULT_TOKENIZER, ChunkingParameters(size, overlap))
    return [text[span.start_offset : span.end_offset] for span in spans]


def words(count: int, start: int = 0) -> str:
    return " ".join(f"w{i}" for i in range(start, start + count))


def test_word_tokenizer_splits_words_punctuation_cjk_and_long_runs() -> None:
    assert tokens_of("Hello, wörld! don't 3.14") == [
        "Hello",
        ",",
        "wörld",
        "!",
        "don",
        "'",
        "t",
        "3",
        ".",
        "14",
    ]
    assert tokens_of("我们去公园。ok") == ["我", "们", "去", "公", "园", "。", "ok"]
    assert tokens_of("a" * 40) == ["a" * 16, "a" * 16, "a" * 8]
    assert tokens_of("🚀​x  \n\t") == ["🚀", "​", "x"]
    assert DEFAULT_TOKENIZER.count("one two, three") == 4
    assert DEFAULT_TOKENIZER.tokenizer_version == "words@1"


@pytest.mark.parametrize(
    ("text", "starts"),
    [
        ("One. Two! Three? Four", ["Two", "Three", "Four"]),
        ("Dr. Smith met J. R. Tolkien. Then", ["Then"]),
        ("Use e.g. this or i.e. that. Next", ["Next"]),
        ("Prices rose approx. five percent. Next", ["Next"]),
        ("Wait... What happened?! Nothing.", ["What", "Nothing"]),
        ('He said "Stop." Then (quietly.) Done', ["Then", "Done"]),
        ("1. First item\n2. Second item", []),
        ("Released in 2026. Next", ["Next"]),
        ("hard wrapped\nline continues. Next", ["Next"]),
        ("version 3.14 and example.com are fine", []),
        ("我们去公园。然后回家！好吗？", ["然", "好"]),
        ("Heading\n\nbody text", ["body"]),
    ],
)
def test_sentence_boundaries(text: str, starts: list[str]) -> None:
    spans = DEFAULT_TOKENIZER.tokenize(text)
    boundaries = Boundaries(text, spans)
    assert [text[spans.starts[k] : spans.ends[k]] for k in boundaries.sentences] == starts


def test_boundary_levels_and_queries() -> None:
    text = "Alpha beta.\nGamma delta.\n\nEpsilon"
    spans = DEFAULT_TOKENIZER.tokenize(text)
    b = Boundaries(text, spans)
    assert (list(b.paragraphs), list(b.lines), list(b.sentences)) == ([6], [3, 6], [3, 6])
    assert [b.strongest(k) for k in range(1, len(b))] == [
        Level.SPACE,
        Level.TOKEN,
        Level.SENTENCE,
        Level.SPACE,
        Level.TOKEN,
        Level.PARAGRAPH,
    ]
    assert list(b.cuts(Level.SPACE, 0, 7)) == [1, 3, 4, 6]
    assert list(b.cuts(Level.SENTENCE, 3, 7)) == [6]
    assert b.first_at_or_after(Level.SENTENCE, 4, 7) == 6
    assert b.first_at_or_after(Level.SENTENCE, 4, 6) is None
    assert b.is_boundary(Level.PARAGRAPH, 0) and b.is_boundary(Level.PARAGRAPH, len(b))


def test_fixed_chunker_uses_exact_windows_and_overlap() -> None:
    spans = FIXED.split(words(20), DEFAULT_TOKENIZER, ChunkingParameters(8, 2))
    assert [(s.first_token, s.end_token) for s in spans] == [(0, 8), (6, 14), (12, 20)]
    assert texts(words(20), FIXED, 8, 0) == [words(8), words(8, 8), words(4, 16)]


def test_sentence_chunker_packs_and_overlaps_whole_sentences() -> None:
    text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
    assert texts(text, SENTENCE, 8, 4) == [
        "One two three. Four five six.",
        "Four five six. Seven eight nine.",
        "Seven eight nine. Ten eleven twelve.",
    ]
    # Without room for a carried sentence there is no overlap.
    assert texts(text, SENTENCE, 8, 0) == [
        "One two three. Four five six.",
        "Seven eight nine. Ten eleven twelve.",
    ]


def test_oversized_sentence_is_cut_at_spaces_with_word_overlap() -> None:
    # One 21-token sentence: cut at spaces; "w19." stays whole; the carry is whole words.
    assert texts(words(20) + ". Short end.", SENTENCE, 8, 2) == [
        words(8),
        words(8, 6),
        words(7, 12),
        "w17 w18 w19. Short end.",
    ]


def test_recursive_chunker_prefers_paragraph_boundaries() -> None:
    # Paragraphs of 6, 9, and 3 tokens; every sentence is 3 tokens.
    text = "Alpha one. Alpha two.\n\nBeta one. Beta two. Beta three.\n\nGamma one."
    assert texts(text, RECURSIVE, 10, 0) == [
        "Alpha one. Alpha two.",
        "Beta one. Beta two. Beta three.",
        "Gamma one.",
    ]
    # Sentence packing fills chunks across paragraphs instead.
    assert texts(text, SENTENCE, 10, 0) == [
        "Alpha one. Alpha two.\n\nBeta one.",
        "Beta two. Beta three.\n\nGamma one.",
    ]
    # Small paragraphs are merged while they fit.
    assert texts(text, RECURSIVE, 16, 0) == [
        "Alpha one. Alpha two.\n\nBeta one. Beta two. Beta three.",
        "Gamma one.",
    ]


def test_recursive_chunker_splits_oversized_paragraphs_by_sentence() -> None:
    text = "One two three. Four five six. Seven eight nine.\n\nTen."
    assert texts(text, RECURSIVE, 8, 0) == [
        "One two three. Four five six.",
        "Seven eight nine.\n\nTen.",
    ]


@pytest.mark.parametrize("chunker", [FIXED, SENTENCE, RECURSIVE], ids=lambda c: c.name)
def test_edge_cases(chunker: Chunker) -> None:
    assert texts("  short text  \n", chunker, 8, 0) == ["short text"]
    assert texts("x", chunker, 8, 4) == ["x"]
    assert chunker.split(" \n\t ", DEFAULT_TOKENIZER, ChunkingParameters(8, 0)) == []
    blob = "b" * 16 * 20  # one unbroken run of twenty tokens
    chunks = texts(blob, chunker, 8, 0)
    assert "".join(chunks) == blob and [len(c) for c in chunks] == [128, 128, 64]
    exact = texts(words(16), chunker, 8, 0)
    assert exact == [words(8), " ".join(f"w{i}" for i in range(8, 16))]


def test_parameters_validate_bounds_and_defaults() -> None:
    assert ChunkingParameters.with_defaults() == ChunkingParameters(256, 32)
    assert ChunkingParameters.with_defaults(512) == ChunkingParameters(512, 64)
    assert ChunkingParameters.with_defaults(64, 0) == ChunkingParameters(64, 0)
    for size, overlap in [(7, 0), (8193, 0), (64, 33), (64, -1)]:
        with pytest.raises(ValueError):
            ChunkingParameters(size, overlap)


def test_registry_resolves_versions_and_marks_the_default() -> None:
    registry = default_registry()
    assert registry.resolve().chunker_version == "recursive@1"
    assert registry.resolve("fixed").chunker_version == "fixed@1"
    assert registry.resolve("sentence@1").chunker_version == "sentence@1"
    for selector in ("semantic", "fixed@9"):
        with pytest.raises(ValueError, match="unknown chunker"):
            registry.resolve(selector)
    assert [(i.chunker, i.default) for i in registry.describe()] == [
        ("fixed@1", False),
        ("recursive@1", True),
        ("sentence@1", False),
    ]
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FixedTokenChunker())
    with pytest.raises(ValueError, match="no default"):
        ChunkerRegistry().resolve()


def build(document: NormalizedDocument, chunker: Chunker = RECURSIVE, **params: int) -> ChunkSet:
    result = chunk_document(
        document,
        chunker,
        DEFAULT_TOKENIZER,
        ChunkingParameters.with_defaults(**params),
        DEFAULT_CHUNK_RULES,
    )
    assert isinstance(result, ChunkSet), result
    return result


def test_chunk_sets_are_deterministic_and_traceable() -> None:
    text = (FIXTURES / "chunking" / "prose.txt").read_text("utf-8")
    document = normalized(text)
    first = build(document, chunk_size=32, overlap=8)
    assert first == build(document, chunk_size=32, overlap=8)
    assert first.fingerprint == configuration_fingerprint(first.configuration)
    assert first.chunk_set_id == chunk_set_id(document.normalization_id, first.fingerprint)
    assert first.chunks_sha256 == chunks_digest(first.chunks)
    assert len(first.chunks) > 3
    for index, chunk in enumerate(first.chunks):
        assert chunk.chunk_id == chunk_id(first.chunk_set_id, index)
        assert chunk.chunk_index == index
        assert chunk.text == text[chunk.start_offset : chunk.end_offset]
        assert chunk.text_sha256 == hashlib.sha256(chunk.text.encode()).hexdigest()
        assert (chunk.normalization_id, chunk.version_id, chunk.fingerprint) == (
            document.normalization_id,
            document.version_id,
            first.fingerprint,
        )
    assert first.configuration["chunker"] == "recursive@1"
    assert first.configuration["tokenizer"] == "words@1"
    assert [rule["rule"] for rule in first.configuration["rules"]] == [
        "input_identity",
        "non_empty",
        "offsets",
        "ordering",
        "coverage",
        "token_bounds",
        "overlap_bounds",
    ]


def test_every_configuration_change_creates_a_new_identity() -> None:
    document = normalized("Alpha beta gamma. " * 40)
    sets = [
        build(document, chunk_size=32, overlap=8),
        build(document, chunk_size=32, overlap=4),
        build(document, chunk_size=48, overlap=8),
        build(document, SENTENCE, chunk_size=32, overlap=8),
        build(document, FIXED, chunk_size=32, overlap=8),
    ]
    assert len({s.fingerprint for s in sets}) == len({s.chunk_set_id for s in sets}) == 5
    assert len({c.chunk_id for s in sets for c in s.chunks}) == sum(len(s.chunks) for s in sets)
    # The same configuration on another Silver artifact of the same version never collides.
    other = document.model_copy(
        update={
            "fingerprint": "e" * 64,
            "normalization_id": normalization_id(document.version_id, "e" * 64),
        }
    )
    assert build(other, chunk_size=32, overlap=8).chunk_set_id != sets[0].chunk_set_id


def test_chunker_failure_and_invalid_input_are_rejections() -> None:
    class Broken(RecursiveChunker):
        name = "broken"

        def split(self, *args: object, **kwargs: object) -> list[ChunkSpan]:
            raise ZeroDivisionError

    document = normalized("Some text.")
    parameters = ChunkingParameters(32, 0)
    broken = chunk_document(document, Broken(), DEFAULT_TOKENIZER, parameters, DEFAULT_CHUNK_RULES)
    assert isinstance(broken, Rejection)
    assert [(v.rule, v.details["code"]) for v in broken.violations] == [("chunk", "chunker_error")]
    assert "ZeroDivisionError" in broken.reason

    tampered = document.model_copy(update={"text": "Other text."})
    rejected = chunk_document(
        tampered, RECURSIVE, DEFAULT_TOKENIZER, parameters, DEFAULT_CHUNK_RULES
    )
    assert isinstance(rejected, Rejection)
    assert [v.rule for v in rejected.violations] == ["input_identity"]
    expected = chunking_configuration(RECURSIVE, DEFAULT_TOKENIZER, parameters, DEFAULT_CHUNK_RULES)
    assert rejected.fingerprint == configuration_fingerprint(expected)


def candidate(
    text: str, spans: list[tuple[int, int, int, int]], size: int = 8, overlap: int = 2
) -> ChunkSetCandidate:
    return ChunkSetCandidate(
        normalized(text),
        tuple(ChunkSpan(*span) for span in spans),
        ChunkingParameters(size, overlap),
        DEFAULT_TOKENIZER,
    )


def violated(value: ChunkSetCandidate) -> list[str]:
    return [violation.rule for violation in DEFAULT_CHUNK_RULES.check(value)]


def test_rules_accept_valid_chunks_and_name_each_defect() -> None:
    text = "a b c d e"  # tokens at offsets 0, 2, 4, 6, 8
    assert violated(candidate(text, [(0, 3, 0, 5), (2, 5, 4, 9)])) == []
    assert violated(candidate(text, [])) == ["non_empty", "coverage"]
    assert violated(candidate(text, [(0, 5, 0, 10)])) == ["offsets"]
    assert violated(candidate(" a b", [(0, 2, 0, 4)])) == ["offsets"]
    assert violated(candidate(text, [(0, 3, 0, 5), (0, 5, 0, 9)], overlap=4)) == ["ordering"]
    assert violated(candidate(text, [(0, 2, 0, 3), (3, 5, 6, 9)])) == ["coverage"]
    assert violated(candidate(text, [(0, 3, 0, 5)])) == ["coverage"]
    assert violated(candidate(text, [(0, 4, 0, 5), (2, 5, 4, 9)])) == ["token_bounds"]
    assert violated(candidate(text, [(0, 5, 0, 9)], size=8)) == []
    assert violated(candidate("a " * 9, [(0, 9, 0, 17)], size=8, overlap=0)) == ["token_bounds"]
    assert violated(candidate(text, [(0, 4, 0, 7), (1, 5, 2, 9)], overlap=2)) == ["overlap_bounds"]
    details = DEFAULT_CHUNK_RULES.check(candidate(text, [(0, 2, 0, 3), (3, 5, 6, 9)]))[0].details
    assert details == {"first_chunk_index": 1, "chunks": 1}


def test_benchmark_reports_boundary_quality_counts_and_runtime() -> None:
    documents = [
        BenchmarkDocument(path.name, path.read_text("utf-8"))
        for path in sorted((FIXTURES / "chunking").glob("*.txt"))
    ]
    reports = benchmark(
        documents, [FIXED, SENTENCE, RECURSIVE], ChunkingParameters(24, 6), repeat=1
    )
    assert [r.chunker for r in reports] == ["fixed@1", "sentence@1", "recursive@1"]
    for report in reports:
        assert report.documents == len(documents) and report.chunks >= len(documents)
        assert report.max_tokens <= 24 and report.fill <= 1
        shares = report.ends.model_dump()
        assert sum(shares.values()) == pytest.approx(1, abs=1e-3)
        assert report.seconds > 0 and report.tokens_per_second > 0
    fixed, sentence, recursive = reports
    assert fixed.document_tokens == sentence.document_tokens == recursive.document_tokens
    assert fixed.ends.mid_word > sentence.ends.mid_word
    assert recursive.ends.paragraph >= sentence.ends.paragraph
    deterministic = benchmark(documents, [SENTENCE], ChunkingParameters(24, 6), repeat=1)[0]
    assert deterministic.model_dump(
        exclude={"seconds", "tokens_per_second"}
    ) == sentence.model_dump(exclude={"seconds", "tokens_per_second"})
    table = format_reports(reports)
    assert table.splitlines()[0].startswith("chunker") and "recursive@1" in table
    with pytest.raises(ValueError, match="empty"):
        benchmark([], [FIXED], ChunkingParameters())


def test_benchmark_corpus_uses_the_pipeline_normalizer() -> None:
    documents, rejected = load_corpus([FIXTURES / "parsing"])
    assert {"empty.txt", "binary.txt", "scanned.pdf"} <= set(rejected)
    names = {document.name for document in documents}
    assert {"article.md", "article.html", "notes.txt", "report.pdf"} <= names
    with pytest.raises(ValueError, match="unsupported"):
        load_corpus([FIXTURES / "parsing" / "article.md.golden.json"])


def test_cli_lists_chunkers_and_runs_the_benchmark() -> None:
    runner = CliRunner()
    listed = runner.invoke(app, ["chunkers"])
    assert listed.exit_code == 0, listed.output
    assert [json.loads(line)["chunker"] for line in listed.output.splitlines()] == [
        "fixed@1",
        "recursive@1",
        "sentence@1",
    ]
    corpus = str(FIXTURES / "chunking")
    table = runner.invoke(
        app, ["benchmark-chunking", corpus, "--chunk-size", "32", "--repeat", "1"]
    )
    assert table.exit_code == 0, table.output
    assert "5 documents" in table.output and "sentence@1" in table.output
    lines = runner.invoke(app, ["benchmark-chunking", corpus, "--json", "--repeat", "1"])
    assert [json.loads(line)["chunk_size"] for line in lines.output.splitlines()] == [256] * 3
    bad = runner.invoke(
        app, ["benchmark-chunking", corpus, "--chunk-size", "64", "--overlap", "40"]
    )
    assert bad.exit_code == 2 and "overlap" in bad.output
