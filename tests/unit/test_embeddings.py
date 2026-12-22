"""Embedding models, vector format, validation rules, registry, and identity."""

import math
from collections.abc import Sequence
from typing import Any
from uuid import uuid4

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from ragforge.config import SentenceTransformerSpec, Settings
from ragforge.domain.contracts import Chunk
from ragforge.domain.identity import (
    configuration_fingerprint,
    embedding_model_id,
    embedding_set_id,
)
from ragforge.embeddings import (
    DEFAULT_INPUT_RULES,
    DEFAULT_VECTOR_RULES,
    EmbedderRegistry,
    EmbeddingCandidate,
    EmbeddingInput,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    SubwordHashingEmbedder,
    default_registry,
    embedding_configuration,
    model_fingerprint,
    vectors,
    vectors_digest,
)
from ragforge.embeddings.validation import Norm
from ragforge.processing.stage import is_transient
from ragforge.processing.validation import RuleSet
from ragforge.storage.qdrant import collection_name

SHA = "a" * 64


def chunk(index: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=uuid4(),
        chunk_set_id=uuid4(),
        normalization_id=uuid4(),
        document_id=uuid4(),
        version_id=uuid4(),
        chunk_index=index,
        text=text,
        text_sha256=SHA,
        token_count=max(1, len(text.split())),
        start_offset=0,
        end_offset=len(text),
        fingerprint=SHA,
    )


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


# hashing@1 -------------------------------------------------------------------


def test_hashing_vectors_are_deterministic_unit_length_and_pinned() -> None:
    model = HashingEmbedder()
    text = "Ingestion is idempotent. Re-running a job never duplicates data."
    first = model.embed_documents([text])[0]
    assert first == HashingEmbedder().embed_query(text)
    assert len(first) == 384 and math.isclose(vectors.norm(first), 1.0, rel_tol=1e-12)
    # The stored bytes are pinned: a change in tokenization, hashing, or weighting
    # must bump the model version, because cached vectors would otherwise be stale.
    assert vectors.digest(vectors.pack(first)) == (
        "a32cc216c8e223ed6f461c4205c708352fcfbc546b17e85e82c39acffba57c1d"
    )


def test_hashing_captures_lexical_overlap_case_insensitively() -> None:
    model = HashingEmbedder()
    query = model.embed_query("embedding migration between models")
    related, unrelated, upper = model.embed_documents(
        [
            "An embedding migration re-embeds chunks with a new model.",
            "PostgreSQL stores document versions and lineage edges.",
            "EMBEDDING MIGRATION BETWEEN MODELS",
        ]
    )
    assert cosine(query, related) > cosine(query, unrelated)
    assert math.isclose(cosine(query, upper), 1.0, rel_tol=1e-9)


def test_hashing_configuration_and_dimension_bounds() -> None:
    small = HashingEmbedder(dimension=64)
    assert small.model == "hashing@1" and small.dimension == 64
    assert len(small.embed_query("x y z")) == 64
    assert model_fingerprint(small) != model_fingerprint(HashingEmbedder())
    assert small.configuration()["parameters"] == {"tokenizer": "words@1", "bigram_weight": 0.5}
    assert small.count_tokens("Hello, world") == 3
    for dimension in (4, 5000):
        with pytest.raises(ValueError, match="dimension"):
            HashingEmbedder(dimension=dimension)


# subword-hashing@1 -----------------------------------------------------------


def test_subword_vectors_are_deterministic_unit_length_and_pinned() -> None:
    model = SubwordHashingEmbedder()
    text = "Ingestion is idempotent. Re-running a job never duplicates data."
    first = model.embed_documents([text])[0]
    assert first == SubwordHashingEmbedder().embed_query(text)
    assert len(first) == 768 and math.isclose(vectors.norm(first), 1.0, rel_tol=1e-12)
    assert vectors.digest(vectors.pack(first)) == (
        "f8edee3d453327d9aed29ca18778c7e05f53014359609b8c7b81a2dd523be88f"
    )


def test_subword_vectors_relate_inflections_and_discount_common_words() -> None:
    new, old = SubwordHashingEmbedder(), HashingEmbedder()
    query, inflected = "retry failure", "Failures were retried."
    assert cosine(new.embed_query(query), new.embed_query(inflected)) > 0.2
    assert abs(cosine(old.embed_query(query), old.embed_query(inflected))) < 0.05
    # Two texts that share nothing but function words are hardly related any more.
    one, other = "what is the name of the bucket", "what is the size of the window"
    assert cosine(new.embed_query(one), new.embed_query(other)) < 0.1
    assert cosine(old.embed_query(one), old.embed_query(other)) > 0.5


def test_subword_vectors_exist_for_text_without_content_words() -> None:
    model = SubwordHashingEmbedder()
    for text in ("the of and", "--- *** |", "a", "数据"):
        assert math.isclose(vectors.norm(model.embed_query(text)), 1.0, rel_tol=1e-9), text
    assert model.max_input_tokens is None and model.count_tokens("Hello, world") == 3


def test_the_built_in_models_never_share_an_identity() -> None:
    new, old = SubwordHashingEmbedder(), HashingEmbedder()
    assert model_fingerprint(new) != model_fingerprint(old)
    # A bare name means its latest version, so a new version of `hashing` would switch every
    # deployment configured with it, without an evaluation.
    registry = default_registry(Settings(_env_file=None))
    assert registry.resolve("hashing").model == "hashing@1"
    assert registry.resolve(None).model == "hashing@1"


# vector format ---------------------------------------------------------------


def test_vectors_are_little_endian_float32() -> None:
    data = vectors.pack([1.0, -2.5])
    assert data == b"\x00\x00\x80\x3f\x00\x00\x20\xc0"
    assert vectors.unpack(data) == [1.0, -2.5]
    assert vectors.unpack(vectors.pack([0.1]))[0] != 0.1  # rounded to float32
    with pytest.raises(ValueError, match="float32"):
        vectors.unpack(b"\x00\x00\x00")


# validation ------------------------------------------------------------------


class LimitedModel(HashingEmbedder):
    """A hashing model that declares an input limit, as subword models do."""

    def __init__(self, limit: int) -> None:
        super().__init__(dimension=16)
        self.limit = limit

    @property
    def max_input_tokens(self) -> int | None:
        return self.limit


def test_input_tokens_rule_rejects_chunks_the_model_would_truncate() -> None:
    chunks = (chunk(0, "one two"), chunk(1, "one two three four five six"))
    assert DEFAULT_INPUT_RULES.check(EmbeddingInput(HashingEmbedder(), chunks)) == []
    assert DEFAULT_INPUT_RULES.check(EmbeddingInput(LimitedModel(6), chunks)) == []
    [violation] = DEFAULT_INPUT_RULES.check(EmbeddingInput(LimitedModel(5), chunks))
    assert violation.rule == "input_tokens"
    assert violation.details == {"first_chunk_index": 1, "chunks": 1, "max_tokens": 6, "limit": 5}


def test_vector_rules_reject_wrong_dimension_nonfinite_and_non_unit_vectors() -> None:
    model = HashingEmbedder(dimension=8)
    chunks = tuple(chunk(i, f"text {i}") for i in range(6))
    unit = [1.0] + [0.0] * 7
    good = EmbeddingCandidate(model, chunks[:1], (tuple(unit),))
    assert DEFAULT_VECTOR_RULES.check(good) == []
    bad = EmbeddingCandidate(
        model,
        chunks,
        (
            tuple(unit),
            tuple(unit[:7]),  # dimension
            (math.nan,) + tuple(unit[1:]),  # finite
            (1e39,) + tuple(unit[1:]),  # beyond float32
            (0.0,) * 8,  # zero
            (0.5,) + (0.0,) * 7,  # not unit length
        ),
    )
    violations = {v.rule: v.details for v in DEFAULT_VECTOR_RULES.check(bad)}
    assert violations["dimension"] == {"first_chunk_index": 1, "chunks": 1, "expected": 8}
    assert violations["finite"] == {"first_chunk_index": 2, "chunks": 2}
    assert violations["norm"] == {"first_chunk_index": 4, "chunks": 2}


def test_rules_are_part_of_the_embedding_fingerprint() -> None:
    model = HashingEmbedder()
    default = embedding_configuration(model, DEFAULT_INPUT_RULES, DEFAULT_VECTOR_RULES)
    strict = embedding_configuration(model, DEFAULT_INPUT_RULES, RuleSet((Norm(tolerance=1e-6),)))
    assert default["model_fingerprint"] == model_fingerprint(model)
    assert configuration_fingerprint(default) != configuration_fingerprint(strict)
    assert [rule["rule"] for rule in default["vector_rules"]] == ["dimension", "finite", "norm"]


# Sentence Transformers -------------------------------------------------------


class FakeTokenizer:
    def __call__(self, text: str, **options: Any) -> dict[str, list[int]]:
        assert options == {"add_special_tokens": True, "truncation": False}
        return {"input_ids": [0, *range(len(text.split())), 1]}


class FakeSentenceTransformer:
    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.tokenizer = FakeTokenizer()
        self.encoded: list[list[str]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, texts: list[str], **options: Any) -> list[list[float]]:
        assert options["normalize_embeddings"] is True and options["batch_size"] == 2
        self.encoded.append(texts)
        return [[1.0] + [0.0] * (self.dimension - 1) for _ in texts]


SPEC = SentenceTransformerSpec(
    name="e5-small-v2",
    model_name="intfloat/e5-small-v2",
    revision="0123456789abcdef",
    dimension=4,
    max_input_tokens=512,
    document_prefix="passage: ",
    query_prefix="query: ",
)


def test_sentence_transformer_loads_lazily_and_applies_prefixes() -> None:
    fake = FakeSentenceTransformer(4)
    loads: list[SentenceTransformerSpec] = []

    def loader(spec: SentenceTransformerSpec) -> FakeSentenceTransformer:
        loads.append(spec)
        return fake

    model = SentenceTransformerEmbedder(SPEC, loader=loader, batch_size=2)
    assert (model.model, model.provider, model.dimension) == (
        "e5-small-v2@1",
        "sentence-transformers",
        4,
    )
    assert model.configuration()["revision"] == SPEC.revision
    assert loads == []  # describing and fingerprinting never load weights
    assert model.embed_documents(["a b", "c"]) == [[1.0, 0.0, 0.0, 0.0]] * 2
    assert model.embed_query("q") == [1.0, 0.0, 0.0, 0.0]
    assert fake.encoded == [["passage: a b", "passage: c"], ["query: q"]]
    assert model.count_tokens("a b c") == 6  # prefix, three words, two special tokens
    assert loads == [SPEC]

    other_revision = SPEC.model_copy(update={"revision": "fedcba9876543210"})
    assert model_fingerprint(SentenceTransformerEmbedder(other_revision)) != model_fingerprint(
        model
    )


def test_sentence_transformer_dimension_must_match_its_spec() -> None:
    model = SentenceTransformerEmbedder(SPEC, loader=lambda spec: FakeSentenceTransformer(8))
    with pytest.raises(RuntimeError, match="produces 8 dimensions"):
        model.embed_query("q")


# registry and identity -------------------------------------------------------


def test_registry_resolves_versions_defaults_and_settings_models() -> None:
    registry = default_registry()
    assert registry.resolve().model == registry.resolve("hashing").model == "hashing@1"
    with pytest.raises(ValueError, match="unknown embedding model"):
        registry.resolve("hashing@2")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(HashingEmbedder())
    with pytest.raises(ValueError, match="no default"):
        EmbedderRegistry().resolve()

    settings = Settings(sentence_transformer_models=[SPEC], default_embedding_model="e5-small-v2")
    configured = default_registry(settings)
    assert configured.resolve().model == "e5-small-v2@1"
    assert [(i.model, i.default, i.revision) for i in configured.describe()] == [
        ("e5-small-v2@1", True, SPEC.revision),
        ("hashing@1", False, None),
        ("subword-hashing@1", False, None),
    ]
    with pytest.raises(ValueError, match="unknown embedding model"):
        default_registry(Settings(default_embedding_model="missing"))


def test_embedding_identity_and_collection_names() -> None:
    fingerprint = model_fingerprint(HashingEmbedder())
    model = embedding_model_id(fingerprint)
    assert model == embedding_model_id(fingerprint)
    chunk_set = uuid4()
    assert embedding_set_id(chunk_set, SHA) == embedding_set_id(chunk_set, SHA)
    assert embedding_set_id(chunk_set, SHA) != embedding_set_id(chunk_set, "b" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        embedding_set_id(chunk_set, "not-a-digest")
    name = collection_name("ragforge", "hashing@1", model)
    assert name == f"ragforge_hashing-1_{model.hex[:12]}"
    first, second = uuid4(), uuid4()
    assert vectors_digest([(first, SHA), (second, SHA)]) != vectors_digest(
        [(second, SHA), (first, SHA)]
    )


def test_qdrant_errors_are_transient_only_when_retrying_can_help() -> None:
    headers = httpx.Headers()
    assert is_transient(ResponseHandlingException(httpx.ConnectError("refused")))
    assert is_transient(UnexpectedResponse(503, "Service Unavailable", b"", headers))
    assert not is_transient(UnexpectedResponse(400, "Bad Request", b"", headers))
