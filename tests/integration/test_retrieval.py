"""M5 acceptance: lexical indexing, BM25/vector/hybrid retrieval, reranking, and evaluation."""

import math
from pathlib import Path
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.evaluation.retrieval import (
    STANDARD_CONFIGURATIONS,
    RetrievalEvaluator,
    load_dataset,
)
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.sequential import Services, build_files
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER
from ragforge.retrieval.lexical import BM25Parameters, LexicalIndexService, bm25_search
from ragforge.retrieval.service import RetrievalRequest, RetrievalService

pytestmark = pytest.mark.integration

DOCUMENTS = {
    "storage.md": (
        "# Storage\n\nPostgreSQL is the control plane. Object storage keeps immutable "
        "Bronze bytes.\n\nQdrant is a rebuildable vector index, never the source of truth.\n"
    ),
    "chunking.md": (
        "# Chunking\n\nThe recursive chunker keeps paragraphs whole when they fit.\n\n"
        "Sentence detection ignores abbreviations such as Dr. and e.g. in running text.\n"
    ),
    "retries.md": (
        "# Retries\n\nTransient connection failures are retried with exponential backoff.\n\n"
        "A quarantine decision is final for its configuration and is never retried.\n"
    ),
}


@pytest.fixture
def services(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    lexical: LexicalIndexService,
) -> Services:
    return Services(ingestion, normalization, chunking, embedding, indexing, lexical)


@pytest.fixture
def corpus(tmp_path: Path, services: Services) -> dict[str, UUID]:
    for name, body in DOCUMENTS.items():
        (tmp_path / name).write_text(body)
    builds = build_files(services, sorted(tmp_path.glob("*.md")))
    assert all(len(b.stages) == 6 for b in builds), builds
    return {Path(b.path).name: UUID(b.document_id) for b in builds}


def count(engine_owner: RetrievalService | LexicalIndexService, table: str) -> int:
    with engine_owner.engine.connect() as connection:
        return int(connection.scalar(text(f"SELECT count(*) FROM {table}")) or 0)


def chunk_set_of(chunking: ChunkingService, normalization: NormalizationService, doc: UUID) -> UUID:
    [record] = normalization.normalizations(doc)[-1:]
    sets = chunking.chunk_sets(record.normalization_id)
    return sets[-1].chunk_set_id


def test_lexical_index_is_idempotent_and_reuses_texts(
    tmp_path: Path,
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    lexical: LexicalIndexService,
) -> None:
    path = tmp_path / "notes.txt"
    paragraphs = [f"Paragraph {n} talks about topic{n} and shared words." for n in range(12)]
    path.write_text("\n\n".join(paragraphs))

    def chunked() -> UUID:
        document = ingestion.ingest_file(path).document_id
        normalized = normalization.normalize(document)
        assert normalized.normalization_id is not None
        result = chunking.chunk(normalized.normalization_id, chunk_size=16, overlap=0)
        assert result.chunk_set_id is not None
        return result.chunk_set_id

    first_set = chunked()
    first = lexical.index(first_set)
    assert (first.outcome, first.analyzer) == ("created", "terms@1")
    assert first.new_text_count == first.chunk_count > 3
    with lexical.engine.connect() as connection:
        postings = dict(
            connection.execute(
                text(
                    "SELECT p.term, sum(p.term_frequency) FROM lexical_postings p "
                    "JOIN chunks c ON c.text_sha256 = p.text_sha256 "
                    "WHERE c.chunk_set_id = :id GROUP BY p.term"
                ),
                {"id": first_set},
            ).all()
        )
    assert postings["paragraph"] == 12 and postings["topic3"] == 1

    with patch.object(LexicalIndexService, "_read_chunks") as read:
        again = lexical.index(first_set)
        read.assert_not_called()
    assert (again.outcome, again.new_text_count) == ("unchanged", first.new_text_count)

    path.write_text("\n\n".join([*paragraphs, "A new closing paragraph."]))
    second = lexical.index(chunked())
    assert second.outcome == "created"
    assert 0 < second.new_text_count < second.chunk_count  # unchanged texts are reused

    with lexical.engine.begin() as connection:
        connection.execute(
            text("UPDATE chunks SET text = upper(text) WHERE chunk_set_id = :id"),
            {"id": first_set},
        )
        connection.execute(
            text("DELETE FROM lexical_index_sets WHERE chunk_set_id = :id"), {"id": first_set}
        )
    with pytest.raises(ArtifactIntegrityError, match="recorded digest"):
        lexical.index(first_set)
    with pytest.raises(NotFoundError, match="Chunk set not found"):
        lexical.index(uuid4())


def test_bm25_scores_match_the_formula(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    lexical: LexicalIndexService,
    tmp_path: Path,
) -> None:
    texts = ["apple apple banana", "apple cherry", "durian"]
    sets = []
    for number, body in enumerate(texts):
        path = tmp_path / f"t{number}.txt"
        path.write_text(body)
        document = ingestion.ingest_file(path).document_id
        normalized = normalization.normalize(document)
        assert normalized.normalization_id is not None
        chunk_set = chunking.chunk(normalized.normalization_id).chunk_set_id
        assert chunk_set is not None
        lexical.index(chunk_set)
        sets.append(chunk_set)
    with lexical.engine.connect() as connection:
        ranked = bm25_search(connection, DEFAULT_ANALYZER, BM25Parameters(), sets, "Apple!", 10)
        chunk_of = {
            row.chunk_set_id: row.chunk_id
            for row in connection.execute(text("SELECT chunk_set_id, chunk_id FROM chunks"))
        }
    n, df, average = 3, 2, (3 + 2 + 1) / 3
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(tf: int, length: int) -> float:
        return idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / average))

    assert ranked == [
        (chunk_of[sets[0]], pytest.approx(score(2, 3))),
        (chunk_of[sets[1]], pytest.approx(score(1, 2))),
    ]


def test_methods_rank_relevant_chunks_and_runs_are_recorded(
    corpus: dict[str, UUID], retrieval: RetrievalService
) -> None:
    queries = {
        "is the vector index the source of truth": "storage.md",
        "how are abbreviations handled by sentence detection": "chunking.md",
        "exponential backoff for transient connection failures": "retries.md",
    }
    for method in ("bm25", "vector", "hybrid"):
        for query, expected in queries.items():
            result = retrieval.retrieve(RetrievalRequest(query=query, method=method, limit=3))
            assert result.hits[0].document_id == corpus[expected], (method, query)
            assert result.corpus.chunk_sets == 3
            assert result.corpus.lexical_chunk_sets == 3
            assert result.corpus.vector_chunk_sets == (0 if method == "bm25" else 3)

    hybrid = retrieval.retrieve(
        RetrievalRequest(query="quarantine decision retried", limit=5, reranker="proximity")
    )
    top = hybrid.hits[0]
    assert top.document_id == corpus["retries.md"] and "quarantine decision" in top.text
    assert {"first_stage"} <= set(top.retriever_ranks)
    assert set(top.retriever_ranks) - {"first_stage"} <= {"bm25", "vector"}
    assert hybrid.reranker == "proximity@1" and hybrid.model == "hashing@1"
    assert hybrid.retrieval_run_id is not None

    stored = retrieval.retrieval_run(hybrid.retrieval_run_id)
    assert stored.fingerprint == hybrid.fingerprint
    assert stored.corpus_sha256 == hybrid.corpus.corpus_sha256
    assert [(h.chunk_id, h.rank, h.score) for h in stored.hits] == [
        (h.chunk_id, h.rank, h.score) for h in hybrid.hits
    ]
    assert stored.query.text == "quarantine decision retried"
    # Identical requests over an identical corpus rank identically.
    again = retrieval.retrieve(
        RetrievalRequest(query="quarantine decision retried", limit=5, reranker="proximity"),
        record=False,
    )
    assert [h.chunk_id for h in again.hits] == [h.chunk_id for h in hybrid.hits]
    assert again.retrieval_run_id is None
    with pytest.raises(NotFoundError, match="Retrieval run not found"):
        retrieval.retrieval_run(uuid4())


def test_corpus_is_current_versions_of_active_documents(
    tmp_path: Path,
    corpus: dict[str, UUID],
    services: Services,
    retrieval: RetrievalService,
) -> None:
    query = RetrievalRequest(query="exponential backoff", method="bm25")
    before = retrieval.retrieve(query)
    assert before.hits[0].document_id == corpus["retries.md"]

    # A new version replaces the old one in the corpus.
    (tmp_path / "retries.md").write_text("# Retries\n\nRetries use a fixed delay now.\n")
    build_files(services, [tmp_path / "retries.md"])
    after = retrieval.retrieve(query)
    assert all("exponential" not in hit.text for hit in after.hits)
    assert after.corpus.chunk_sets == 3
    assert after.corpus.corpus_sha256 != before.corpus.corpus_sha256

    services.ingestion.delete_document(corpus["storage.md"])
    deleted = retrieval.retrieve(RetrievalRequest(query="vector index source of truth"))
    assert corpus["storage.md"] not in {hit.document_id for hit in deleted.hits}
    assert deleted.corpus.chunk_sets == 2

    only = retrieval.retrieve(
        RetrievalRequest(query="paragraphs", filters={"document_ids": [str(corpus["chunking.md"])]})
    )
    assert {hit.document_id for hit in only.hits} == {corpus["chunking.md"]}
    assert only.corpus.chunk_sets == 1


def test_chunk_sets_without_an_index_are_reported_not_searched(
    tmp_path: Path,
    services: Services,
    retrieval: RetrievalService,
) -> None:
    path = tmp_path / "partial.md"
    path.write_text("# Partial\n\nThis document is chunked but never indexed.\n")
    document = services.ingestion.ingest_file(path).document_id
    normalized = services.normalization.normalize(document)
    assert normalized.normalization_id is not None
    services.chunking.chunk(normalized.normalization_id)
    result = retrieval.retrieve(RetrievalRequest(query="never indexed"))
    assert (result.corpus.chunk_sets, result.corpus.lexical_chunk_sets) == (1, 0)
    assert result.corpus.vector_chunk_sets == 0 and result.hits == []


def test_evaluation_scores_configurations_and_records_runs(
    tmp_path: Path, corpus: dict[str, UUID], retrieval: RetrievalService
) -> None:
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(
        '{"id": "s", "question": "Is Qdrant the source of truth?", '
        '"documents": ["storage.md"], "evidence": ["never the source of truth"]}\n'
        '{"id": "c", "question": "Does the chunker keep paragraphs whole?", '
        '"documents": ["chunking.md"]}\n'
        '{"id": "x", "question": "Unanswerable", "documents": ["retries.md"], '
        '"evidence": ["text that does not exist"]}\n'
    )
    loaded = load_dataset(dataset, tmp_path)
    evaluator = RetrievalEvaluator(retrieval)
    reports = evaluator.evaluate(loaded, STANDARD_CONFIGURATIONS, k=5)
    assert [r.label for r in reports] == ["bm25", "vector", "hybrid", "hybrid+proximity"]
    for report in reports:
        assert (report.queries, report.unanswerable) == (2, ["x"])
        assert report.metrics["document_recall"] == 1.0
        assert 0 < report.metrics["mrr"] <= 1 and report.evaluation_run_id is not None
    bm25 = reports[0]
    [storage] = [r for r in bm25.results if r.example_id == "s"]
    assert storage.relevant_chunks == 1 and storage.relevant_ranks == [1]
    assert storage.metrics["ndcg"] == 1.0
    runs = evaluator.runs()
    assert [(r["method"], r["reranker"]) for r in runs] == [
        ("bm25", None),
        ("vector", None),
        ("hybrid", None),
        ("hybrid", "proximity@1"),
    ]
    assert runs[0]["metrics"]["unanswerable"] == 1
    assert runs[0]["dataset_sha256"] == loaded.sha256

    repeated = evaluator.evaluate(loaded, STANDARD_CONFIGURATIONS[:1], k=5, record=False)
    assert repeated[0].metrics == bm25.metrics and repeated[0].evaluation_run_id is None
    with pytest.raises(ValueError, match="k must be"):
        evaluator.evaluate(loaded, STANDARD_CONFIGURATIONS, k=0)


def test_api_retrieve_inspect_and_errors(
    corpus: dict[str, UUID], services: Services, retrieval: RetrievalService
) -> None:
    app_services = (
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )
    correlation = str(uuid4())
    with TestClient(create_app(*app_services)) as client:
        response = client.post(
            "/retrieve",
            json={"query": "exponential backoff", "limit": 2, "reranker": "proximity"},
            headers={"X-Correlation-ID": correlation},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["correlation_id"] == correlation and len(body["hits"]) == 2
        assert body["hits"][0]["document_id"] == str(corpus["retries.md"])
        stored = client.get(f"/retrieval-runs/{body['retrieval_run_id']}").json()
        assert [h["chunk_id"] for h in stored["hits"]] == [h["chunk_id"] for h in body["hits"]]
        assert [r["reranker"] for r in client.get("/rerankers").json()] == ["proximity@1"]
        assert client.get("/evaluation-runs").json() == []
        chunk_set = body["hits"][0]["chunk_id"]
        assert "ragforge_retrieval_requests_total" in client.get("/metrics").text

        sets = client.get(f"/chunks/{chunk_set}").json()["chunk_set_id"]
        indexed = client.post(f"/chunk-sets/{sets}/lexical-index").json()
        assert indexed["outcome"] == "unchanged"
        checks = [
            (client.post("/retrieve", json={"query": ""}), 422),
            (client.post("/retrieve", json={"query": "x", "method": "magic"}), 422),
            (client.post("/retrieve", json={"query": "x", "reranker": "missing"}), 422),
            (client.post("/retrieve", json={"query": "x", "filters": {"source": "a"}}), 422),
            (client.post("/retrieve", json={"query": "x", "limit": 101}), 422),
            (client.get(f"/retrieval-runs/{uuid4()}"), 404),
            (client.post(f"/chunk-sets/{uuid4()}/lexical-index"), 404),
        ]
        for result, status in checks:
            assert result.status_code == status, result.text


def test_cli_build_retrieve_and_evaluate(
    tmp_path: Path, services: Services, retrieval: RetrievalService
) -> None:
    for name, body in DOCUMENTS.items():
        (tmp_path / name).write_text(body)
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(
        '{"id": "s", "question": "vector index source of truth", "documents": ["storage.md"]}\n'
    )
    settings = services.ingestion.settings
    runner = CliRunner()
    with (
        patch("ragforge.cli.get_settings", return_value=settings),
        patch("ragforge.cli.IngestionService.from_settings", return_value=services.ingestion),
        patch("ragforge.cli.qdrant_client", return_value=services.indexing.client),
        patch("ragforge.cli.RetrievalService.from_settings", return_value=retrieval),
        patch("ragforge.cli.LexicalIndexService.from_settings", return_value=services.lexical),
        patch.object(services.indexing.client, "close"),
        patch.object(services.ingestion.engine, "dispose"),
    ):
        built = runner.invoke(app, ["build", str(tmp_path)])
        rebuilt = runner.invoke(app, ["build", str(tmp_path)])
        found = runner.invoke(app, ["retrieve", "exponential backoff", "--method", "bm25"])
        as_json = runner.invoke(app, ["retrieve", "backoff", "--json", "--no-record"])
        bad = runner.invoke(app, ["retrieve", "x", "--method", "magic"])
        evaluated = runner.invoke(
            app, ["evaluate-retrieval", str(dataset), "--root", str(tmp_path), "--k", "3"]
        )
        chosen = runner.invoke(
            app,
            [
                "evaluate-retrieval",
                str(dataset),
                "--root",
                str(tmp_path),
                "--configuration",
                "bm25+proximity",
                "--json",
                "--no-record",
            ],
        )
        listed = runner.invoke(app, ["rerankers"])
    assert built.exit_code == 0, built.output
    assert built.output.count('"indexing":"created"') == 3
    assert rebuilt.output.count('"ingestion":"unchanged"') == 3
    assert '"embedding":"unchanged"' in rebuilt.output
    assert found.exit_code == 0 and "bm25: " in found.output and "Retries" in found.output
    assert '"retrieval_run_id":null' in as_json.output
    assert bad.exit_code == 2 and "method" in bad.output
    assert evaluated.exit_code == 0, evaluated.output
    assert "hybrid+proximity" in evaluated.output and "1 questions" in evaluated.output
    assert chosen.exit_code == 0 and '"label":"bm25+proximity"' in chosen.output
    assert listed.exit_code == 0 and "proximity@1" in listed.output


def test_request_errors(retrieval: RetrievalService, lexical: LexicalIndexService) -> None:
    with pytest.raises(ValueError, match="unknown reranker"):
        retrieval.retrieve(RetrievalRequest(query="x", reranker="missing"))
    empty = retrieval.retrieve(RetrievalRequest(query="anything"), record=False)
    assert empty.hits == [] and empty.corpus.chunk_sets == 0
    assert count(retrieval, "retrieval_runs") == 0
    with pytest.raises(NotFoundError):
        lexical.index(uuid4())


def test_deleted_documents_cannot_be_lexically_indexed(
    corpus: dict[str, UUID],
    services: Services,
    lexical: LexicalIndexService,
) -> None:
    chunk_set = chunk_set_of(services.chunking, services.normalization, corpus["storage.md"])
    services.ingestion.delete_document(corpus["storage.md"])
    with pytest.raises(ConflictError, match="deleted"):
        lexical.index(chunk_set)
