"""Normalization, validation rules, parser registry, and fingerprint semantics."""

import hashlib
from dataclasses import replace
from uuid import uuid4

import pytest

from ragforge.domain.contracts import Violation
from ragforge.domain.identity import document_id, normalization_id, version_id
from ragforge.processing.normalization import (
    Candidate,
    Provenance,
    Rejection,
    normalization_fingerprint,
    normalize_document,
    normalize_language,
    normalize_metadata,
    normalize_text,
    serialize_artifact,
    title_from_uri,
)
from ragforge.processing.parsers import (
    MarkdownParser,
    ParsedDocument,
    ParseError,
    Parser,
    ParserRegistry,
    Segment,
    TextParser,
    default_registry,
)
from ragforge.processing.parsers.text import decode_text
from ragforge.processing.validation import (
    DEFAULT_RULES,
    MetadataSchema,
    NonEmptyText,
    ReplacementCharacters,
    Rule,
    RuleSet,
)


def provenance(uri: str = "upload://local/doc.txt", data: bytes = b"x") -> Provenance:
    document = document_id("upload", uri)
    sha = hashlib.sha256(data).hexdigest()
    return Provenance(document, version_id(document, sha), "upload", uri, "text/plain", sha)


def candidate(text: str = "text", **changes: object) -> Candidate:
    base = Candidate(provenance(), text, "title", None, {}, (), ())
    return replace(base, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a\r\nb\rc", "a\nb\nc"),
        ("  keep indent\n\tand tabs", "  keep indent\n    and tabs"),
        ("a   b\t\tc\u00a0d\u3000e", "a b c d e"),
        ("trailing   \nspaces\t", "trailing\nspaces"),
        ("one\n\n\n\n\ntwo", "one\n\ntwo"),
        ("\n\n  lead and trail  \n\n", "  lead and trail"),
        ("e\u0301", "\u00e9"),
        ("\ufb03x \ufb02y", "ffix fly"),
        ("zero\u200bwidth soft\u00adhyphen\ufeff", "zerowidth softhyphen"),
        ("joiners \u200d\u200c kept", "joiners \u200d\u200c kept"),
        ("line\u2028sep\u2029para\x0cpage", "line\nsep\npara\npage"),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == (expected, 0)


def test_control_characters_are_removed_and_counted() -> None:
    assert normalize_text("a\x00b\x07c\x7fd\x9fe\ud800") == ("abcde", 5)


def test_normalization_is_idempotent() -> None:
    text, _ = normalize_text("  A\u00a0 b \r\n\r\n\r\n\tc\ufb01\x07 ")
    assert normalize_text(text) == (text, 0)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("en", "en"),
        ("EN-us", "en-US"),
        ("zh_hant_tw", "zh-Hant-TW"),
        ("es-419", "es-419"),
        ("de-DE-1996", "de-DE-1996"),
        ("en-GB, fr", "en-GB"),
        (" und ", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_language(raw: str | None, expected: str | None) -> None:
    assert normalize_language(raw) == expected


@pytest.mark.parametrize("raw", ["english", "e", "en-", "12", "en us"])
def test_invalid_language_tags_raise(raw: str) -> None:
    with pytest.raises(ValueError):
        normalize_language(raw)


def test_invalid_declared_language_is_dropped_with_a_warning() -> None:
    class Declares(TextParser):
        def _parse(self, data: bytes) -> ParsedDocument:
            return ParsedDocument((Segment("body"),), language="not a language")

    result = normalize_document(b"x", provenance(), Declares(), DEFAULT_RULES)
    assert not isinstance(result, Rejection)
    assert result.language is None
    assert result.warnings == ["ignored invalid language tag 'not a language'"]


def test_metadata_and_titles() -> None:
    assert normalize_metadata(
        {"a": " x\u00a0 y ", "b": [" k ", "k", "", None], "c": {}, 1: True, "f": float("nan")}
    ) == {"a": "x y", "b": ["k"], "1": True, "f": "nan"}
    assert title_from_uri("file:///c:/docs/Read%20Me.md") == "Read Me"
    assert title_from_uri("upload://local/.md") == ".md"
    assert title_from_uri("upload://local/") == "untitled"


def test_text_decoding_policy() -> None:
    assert decode_text("caf\u00e9".encode()).encoding == "utf-8"
    assert decode_text(b"\xef\xbb\xbfhi").text == "hi"
    assert decode_text("hi".encode("utf-32")).text == "hi"
    with pytest.raises(ParseError) as error:
        decode_text(b"a\x00b")
    assert error.value.code == "binary_content"
    with pytest.raises(ParseError) as error:
        decode_text(b"\xff\xfe\x00\xd8")  # UTF-16 mark followed by a lone surrogate
    assert error.value.code == "invalid_encoding"


def test_rules_report_specific_violations() -> None:
    assert NonEmptyText().check(candidate("text")) is None
    assert NonEmptyText().check(candidate("-- ** --")) == Violation(
        rule="non_empty_text",
        message="document has no extractable text",
        details={"characters": 8, "alphanumeric": 0},
    )
    short = NonEmptyText(min_alnum_chars=10).check(candidate("abc"))
    assert short is not None and short.message == "document has 3 letters or digits; 10 required"
    assert ReplacementCharacters().check(candidate("a" * 99 + "\ufffd")) is None
    assert ReplacementCharacters().check(candidate("a" * 9 + "\ufffd")) is not None
    assert MetadataSchema().check(candidate(metadata={"k": "v"})) is None
    assert MetadataSchema(max_bytes=4).check(candidate(metadata={"k": "v"})) is not None
    assert MetadataSchema().check(candidate(metadata={1: "v"})) is not None


def test_identity_and_source_rules_detect_corrupt_provenance() -> None:
    wrong = replace(candidate().provenance, version_id=uuid4())
    violations = DEFAULT_RULES.check(candidate(provenance=wrong))
    assert [v.rule for v in violations] == ["identity"]
    bad_source = replace(candidate().provenance, source="Not Valid")
    assert "valid_source" in [v.rule for v in DEFAULT_RULES.check(candidate(provenance=bad_source))]


def test_rule_sets_compose_and_reject_duplicates() -> None:
    class Shouting(Rule):
        name = "no_shouting"

        def check(self, candidate: Candidate) -> Violation | None:
            if candidate.text.isupper():
                return Violation(rule=self.name, message="text is all upper case")
            return None

    combined = DEFAULT_RULES + RuleSet((Shouting(),))
    assert [v.rule for v in combined.check(candidate("LOUD"))] == ["no_shouting"]
    assert combined.configuration()[-1] == {"rule": "no_shouting"}
    with pytest.raises(ValueError, match="unique"):
        DEFAULT_RULES + RuleSet((NonEmptyText(),))


def test_fingerprint_covers_parser_and_rule_configuration() -> None:
    text, markdown = TextParser(), MarkdownParser()
    base = normalization_fingerprint(markdown, DEFAULT_RULES)
    assert base == normalization_fingerprint(MarkdownParser(), DEFAULT_RULES)
    assert base != normalization_fingerprint(text, DEFAULT_RULES)
    stricter = RuleSet(
        tuple(NonEmptyText(5) if r.name == "non_empty_text" else r for r in DEFAULT_RULES.rules)
    )
    assert base != normalization_fingerprint(markdown, stricter)


def test_artifact_is_deterministic_and_identified_by_configuration() -> None:
    data = b"# Title\n\nBody"
    source = replace(provenance(data=data), mime_type="text/markdown")
    first = normalize_document(data, source, MarkdownParser(), DEFAULT_RULES)
    second = normalize_document(data, source, MarkdownParser(), DEFAULT_RULES)
    assert not isinstance(first, Rejection) and not isinstance(second, Rejection)
    assert serialize_artifact(first) == serialize_artifact(second)
    assert first.normalization_id == normalization_id(source.version_id, first.fingerprint)
    assert first.text_sha256 == hashlib.sha256(b"Title\n\nBody").hexdigest()
    as_text = normalize_document(data, source, TextParser(), DEFAULT_RULES)
    assert not isinstance(as_text, Rejection)
    assert as_text.normalization_id != first.normalization_id
    assert as_text.text == "# Title\n\nBody"


def test_unexpected_parser_exceptions_become_parse_violations() -> None:
    class Broken(TextParser):
        def _parse(self, data: bytes) -> ParsedDocument:
            raise KeyError("boom")

    result = normalize_document(b"x", provenance(), Broken(), DEFAULT_RULES)
    assert isinstance(result, Rejection)
    assert result.violations[0].details == {"code": "parser_error", "parser": "text@1"}


def test_registry_selection() -> None:
    registry = default_registry()
    assert registry.resolve("text/markdown").parser_version == "markdown@1"
    assert registry.resolve("text/markdown", "text").parser_version == "text@1"
    assert registry.resolve("text/markdown", "text@1").parser_version == "text@1"

    class TextV2(TextParser):
        version = 2

    registry.register(TextV2())
    assert registry.resolve("text/plain", "text").parser_version == "text@2"
    assert registry.resolve("text/plain").parser_version == "text@1"  # defaults are explicit
    for mime, selector, message in [
        ("text/html", "pdf", "does not support"),
        ("text/plain", "nope", "unknown parser"),
        ("text/plain", "text@9", "unknown parser"),
        ("image/png", None, "no default parser"),
    ]:
        with pytest.raises(ValueError, match=message):
            registry.resolve(mime, selector)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(TextParser())
    with pytest.raises(ValueError, match="does not support"):
        ParserRegistry().register(MarkdownParser(), default_for=("text/html",))
    info = {item.parser: item for item in default_registry().describe()}
    assert info["text@1"].default_for == ["text/plain"]
    assert isinstance(registry.resolve("text/plain"), Parser)
