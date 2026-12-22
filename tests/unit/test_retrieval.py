"""Analyzer, ranking metrics, fusion, rerankers, plans, and dataset loading."""

import math
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine

from ragforge.config import CrossEncoderSpec, Settings
from ragforge.domain.identity import configuration_fingerprint, document_id
from ragforge.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from ragforge.evaluation.retrieval import load_dataset
from ragforge.ingestion.service import canonical_file
from ragforge.processing.chunking import (
    DEFAULT_CHUNK_RULES,
    DEFAULT_TOKENIZER,
    ChunkingParameters,
    RecursiveChunker,
    chunking_configuration,
)
from ragforge.retrieval.analyzer import TermAnalyzer
from ragforge.retrieval.lexical import BM25Parameters
from ragforge.retrieval.rerankers import (
    CrossEncoderReranker,
    ProximityReranker,
    default_registry,
    minimal_window,
)
from ragforge.retrieval.service import (
    RetrievalRequest,
    RetrievalService,
    default_chunking_fingerprint,
    reciprocal_rank_fusion,
)


def test_terms_keep_words_and_digits_case_folded() -> None:
    analyzer = TermAnalyzer()
    assert analyzer.analyzer_version == "terms@1"
    assert analyzer.terms("Qdrant's HNSW-index, v2.1 (Straße) 東京!") == [
        "qdrant",
        "s",
        "hnsw",
        "index",
        "v2",
        "1",
        "strasse",
        "東",
        "京",
    ]
    assert analyzer.terms("--- !!! ...") == []


def test_ranking_metrics_match_hand_computed_values() -> None:
    ranking = [False, True, False, True, False]
    assert precision_at_k(ranking, 5) == pytest.approx(0.4)
    assert recall_at_k(ranking, 4, 5) == pytest.approx(0.5)
    assert recall_at_k(ranking, 0, 5) == 0.0
    assert reciprocal_rank(ranking, 5) == pytest.approx(0.5)
    assert reciprocal_rank(ranking, 1) == 0.0
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(ranking, 2, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k([True, True], 2, 2) == pytest.approx(1.0)
    assert ndcg_at_k([False], 0, 1) == 0.0


def test_reciprocal_rank_fusion_sums_reciprocal_ranks_and_breaks_ties_by_id() -> None:
    a, b, c = (UUID(int=n) for n in (1, 2, 3))
    fused = reciprocal_rank_fusion({"bm25": [a, b], "vector": [c, b]}, k=60)
    assert [chunk for chunk, _, _ in fused] == [b, a, c]
    assert fused[0][1] == pytest.approx(2 / 62)
    assert fused[0][2] == {"bm25": 2, "vector": 2}
    # a and c have the same score; the smaller ID wins.
    assert fused[1][1] == fused[2][1]


def test_minimal_window_and_proximity_scores() -> None:
    assert minimal_window([[0, 9], [5], [10]]) == 6  # positions 5, 9, 10
    assert minimal_window([[3]]) == 1
    with pytest.raises(ValueError):
        minimal_window([[]])
    reranker = ProximityReranker()
    adjacent, apart, partial, none = reranker.score(
        "vector index",
        [
            "the vector index is rebuildable",
            "a vector stored long before the index",
            "a vector only",
            "nothing relevant",
        ],
    )
    assert adjacent == pytest.approx(1.5)
    assert 1 < apart < adjacent
    assert partial == pytest.approx(0.5 * 1.5)
    assert none == 0.0
    assert reranker.score("!!!", ["anything"]) == [0.0]


class FakeCrossEncoder:
    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], **options: Any) -> list[float]:
        assert options == {"batch_size": 4, "show_progress_bar": False}
        self.pairs.extend(pairs)
        return [float(len(text)) for _, text in pairs]


def test_cross_encoder_loads_lazily_and_registry_resolves_rerankers() -> None:
    spec = CrossEncoderSpec(
        name="ms-marco", model_name="cross-encoder/x", revision="0123456789", max_input_tokens=512
    )
    fake = FakeCrossEncoder()
    loads: list[CrossEncoderSpec] = []
    reranker = CrossEncoderReranker(spec, loader=lambda s: loads.append(s) or fake, batch_size=4)
    assert reranker.configuration()["revision"] == "0123456789" and loads == []
    assert reranker.score("q", []) == [] and loads == []
    assert reranker.score("q", ["ab", "abc"]) == [2.0, 3.0]
    assert fake.pairs == [("q", "ab"), ("q", "abc")] and loads == [spec]

    registry = default_registry(Settings(cross_encoder_models=[spec]))
    assert registry.resolve("proximity").reranker == "proximity@1"
    assert registry.resolve("ms-marco@1").reranker == "ms-marco@1"
    assert [info.reranker for info in registry.describe()] == ["ms-marco@1", "proximity@1"]
    with pytest.raises(ValueError, match="unknown reranker"):
        registry.resolve("missing")


def service() -> RetrievalService:
    # Planning reads the database only to find the serving model, when a request names none.
    return RetrievalService(
        create_engine("postgresql+psycopg://invalid/none"),
        QdrantClient(location=":memory:"),
        Settings(),
    )


def test_plans_fingerprint_everything_that_changes_rankings() -> None:
    retrieval = service()
    bm25 = retrieval.plan(RetrievalRequest(query="x", method="bm25"))
    assert bm25.model is None and "model" not in bm25.configuration
    assert bm25.configuration["bm25"] == {"k1": 1.2, "b": 0.75}
    assert bm25.fingerprint == configuration_fingerprint(bm25.configuration)
    hybrid = retrieval.plan(RetrievalRequest(query="x", model="hashing"))
    reranked = retrieval.plan(RetrievalRequest(query="x", model="hashing", reranker="proximity"))
    other_query = retrieval.plan(
        RetrievalRequest(query="something else", model="hashing", limit=50)
    )
    assert hybrid.model is not None and hybrid.configuration["rrf_k"] == 60
    assert len({bm25.fingerprint, hybrid.fingerprint, reranked.fingerprint}) == 3
    assert other_query.fingerprint == hybrid.fingerprint  # the query is not configuration
    with pytest.raises(ValueError, match="does not use an embedding model"):
        retrieval.plan(RetrievalRequest(query="x", method="bm25", model="hashing"))
    with pytest.raises(ValueError, match="unknown embedding model"):
        retrieval.plan(RetrievalRequest(query="x", model="missing"))
    with pytest.raises(ValueError, match="BM25"):
        BM25Parameters(k1=-1)


def test_default_chunking_fingerprint_matches_the_default_chunk_configuration() -> None:
    configuration = chunking_configuration(
        RecursiveChunker(), DEFAULT_TOKENIZER, ChunkingParameters(256, 32), DEFAULT_CHUNK_RULES
    )
    assert default_chunking_fingerprint() == configuration_fingerprint(configuration)


def test_document_filters_are_validated() -> None:
    retrieval = service()
    with pytest.raises(ValueError, match="unsupported filters: source"):
        retrieval.retrieve(RetrievalRequest(query="x", filters={"source": "web"}))
    for bad in ([], ["not-a-uuid"], "x"):
        with pytest.raises(ValueError, match="document_ids"):
            retrieval.retrieve(RetrievalRequest(query="x", filters={"document_ids": bad}))


def test_dataset_lines_resolve_to_filesystem_document_ids(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    doc = tmp_path / "docs" / "a.md"
    doc.write_text("# A\n")
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(
        '{"id": "q1", "question": "What?", "documents": ["docs/a.md"], "evidence": ["A"]}\n\n'
    )
    loaded = load_dataset(dataset, tmp_path)
    [example] = loaded.examples
    assert example.relevant_document_ids == [
        document_id("filesystem", canonical_file(doc).as_uri())
    ]
    assert (example.example_id, example.relevant_evidence) == ("q1", ["A"])
    assert len(loaded.sha256) == 64 and loaded.name == "set.jsonl"

    for content, message in (
        ('{"id": "q1", "question": "Q", "documents": ["missing.md"]}', "does not exist"),
        ('{"id": "q1", "question": "Q", "documents": []}', "set.jsonl:1"),
        (
            '{"id": "q1", "question": "Q", "documents": ["docs/a.md"]}\n' * 2,
            "duplicate id q1",
        ),
        ("\n", "no examples"),
    ):
        dataset.write_text(content)
        with pytest.raises(ValueError, match=message):
            load_dataset(dataset, tmp_path)
