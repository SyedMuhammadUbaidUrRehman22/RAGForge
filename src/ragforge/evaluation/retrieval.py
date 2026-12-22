"""Retrieval benchmark: run a labelled question set against stored retrieval configurations.

A dataset is JSON Lines; each line names the files that answer a question
(relative to a root directory, resolved to document IDs exactly as `ragforge
ingest` derives them) and, optionally, exact evidence passages:

    {"id": "q01", "question": "...", "documents": ["docs/x.md"], "evidence": ["..."]}

A chunk is relevant when it belongs to a relevant document and, if evidence is
given, contains one of the passages (case-folded, whitespace collapsed). The
relevant chunks are enumerated in the corpus itself, so the same labels score any
chunking configuration. Questions with no relevant chunk in the corpus (for
example, evidence split across a chunk boundary) are counted and excluded.

Chunk-level metrics are Recall@K, Precision@K, MRR, and nDCG@K; document-level
metrics are Recall@K and MRR over the distinct documents in ranked order.
"""

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID, uuid4

import orjson
from pydantic import BaseModel, Field, JsonValue
from sqlalchemy import text

from ragforge.domain.contracts import EvaluationExample
from ragforge.domain.identity import document_id
from ragforge.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from ragforge.ingestion.service import canonical_file
from ragforge.retrieval.service import RetrievalRequest, RetrievalService, register_configuration

METRICS = (
    "recall",
    "precision",
    "mrr",
    "ndcg",
    "document_recall",
    "document_mrr",
)
_SPACE = re.compile(r"\s+")


class DatasetLine(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    question: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)


class Dataset(BaseModel):
    name: str
    sha256: str
    examples: list[EvaluationExample]


class QueryResult(BaseModel):
    example_id: str
    relevant_chunks: int
    relevant_ranks: list[int]
    metrics: dict[str, float]


class EvaluationReport(BaseModel):
    evaluation_run_id: UUID | None
    label: str
    method: str
    reranker: str | None
    model: str | None
    fingerprint: str
    corpus_sha256: str
    k: int
    queries: int
    unanswerable: list[str]
    metrics: dict[str, float]
    mean_latency_ms: float
    results: list[QueryResult]


def _key(passage: str) -> str:
    return _SPACE.sub(" ", passage).strip().casefold()


def load_dataset(path: Path, root: Path) -> Dataset:
    data = path.read_bytes()
    examples = []
    seen: set[str] = set()
    for number, line in enumerate(data.decode().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = DatasetLine.model_validate_json(line)
        except ValueError as error:
            raise ValueError(f"{path.name}:{number}: {error}") from error
        if item.id in seen:
            raise ValueError(f"{path.name}:{number}: duplicate id {item.id}")
        seen.add(item.id)
        documents = []
        for name in item.documents:
            try:
                file = canonical_file(root / name)
            except FileNotFoundError as error:
                raise ValueError(f"{path.name}:{number}: {name} does not exist") from error
            documents.append(document_id("filesystem", file.as_uri()))
        examples.append(
            EvaluationExample(
                example_id=item.id,
                question=item.question,
                relevant_document_ids=documents,
                relevant_evidence=item.evidence,
            )
        )
    if not examples:
        raise ValueError(f"{path.name} contains no examples")
    return Dataset(name=path.name, sha256=hashlib.sha256(data).hexdigest(), examples=examples)


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values) if values else 0.0


class RetrievalEvaluator:
    def __init__(self, retrieval: RetrievalService) -> None:
        self.retrieval = retrieval

    def evaluate(
        self,
        dataset: Dataset,
        configurations: Sequence[RetrievalRequest],
        k: int = 10,
        record: bool = True,
    ) -> list[EvaluationReport]:
        """Run every example under every configuration (the request's query is ignored)."""

        if not 0 < k <= 100:
            raise ValueError("k must be between 1 and 100")
        return [self._evaluate(dataset, template, k, record) for template in configurations]

    def _evaluate(
        self, dataset: Dataset, template: RetrievalRequest, k: int, record: bool
    ) -> EvaluationReport:
        plan = self.retrieval.plan(template)
        if plan.model is not None:
            # A promotion in the middle must not mix two models in one evaluation.
            template = template.model_copy(update={"model": plan.model.model})
        with self.retrieval.engine.connect() as connection:
            corpus = self.retrieval.corpus(connection, plan)
        results: list[QueryResult] = []
        unanswerable: list[str] = []
        latencies: list[float] = []
        for example in dataset.examples:
            relevant = self._relevant_chunks(corpus.chunk_sets, example)
            if not relevant:
                unanswerable.append(example.example_id)
                continue
            request = template.model_copy(update={"query": example.question, "limit": k})
            result = self.retrieval.retrieve(request, record=False)
            latencies.append(result.duration_seconds)
            flags = [hit.chunk_id in relevant for hit in result.hits]
            documents: list[UUID] = []
            for hit in result.hits:
                if hit.document_id not in documents:
                    documents.append(hit.document_id)
            wanted = set(example.relevant_document_ids)
            document_flags = [document in wanted for document in documents]
            results.append(
                QueryResult(
                    example_id=example.example_id,
                    relevant_chunks=len(relevant),
                    relevant_ranks=[rank for rank, hit in enumerate(flags, start=1) if hit],
                    metrics={
                        "recall": recall_at_k(flags, len(relevant), k),
                        "precision": precision_at_k(flags, k),
                        "mrr": reciprocal_rank(flags, k),
                        "ndcg": ndcg_at_k(flags, len(relevant), k),
                        "document_recall": recall_at_k(document_flags, len(wanted), k),
                        "document_mrr": reciprocal_rank(document_flags, k),
                    },
                )
            )
        if not results:
            raise ValueError("no example has a relevant chunk in the corpus")
        metrics = {name: _mean([r.metrics[name] for r in results]) for name in METRICS}
        report = EvaluationReport(
            evaluation_run_id=None,
            label=_label(template),
            method=template.method,
            reranker=plan.reranker.reranker if plan.reranker else None,
            model=plan.model.model if plan.model else None,
            fingerprint=plan.fingerprint,
            corpus_sha256=corpus.digest,
            k=k,
            queries=len(results),
            unanswerable=unanswerable,
            metrics=metrics,
            mean_latency_ms=_mean(latencies) * 1000,
            results=results,
        )
        if record:
            report.evaluation_run_id = uuid4()
            with self.retrieval.engine.begin() as connection:
                register_configuration(connection, plan)
                connection.execute(
                    text(
                        "INSERT INTO evaluation_runs (evaluation_run_id, dataset, dataset_sha256, "
                        "fingerprint, corpus_sha256, k, query_count, metrics, results) VALUES "
                        "(:id, :dataset, :sha, :fingerprint, :corpus, :k, :count, "
                        "CAST(:metrics AS jsonb), CAST(:results AS jsonb))"
                    ),
                    {
                        "id": report.evaluation_run_id,
                        "dataset": dataset.name,
                        "sha": dataset.sha256,
                        "fingerprint": plan.fingerprint,
                        "corpus": corpus.digest,
                        "k": k,
                        "count": len(results),
                        "metrics": orjson.dumps(
                            {**metrics, "unanswerable": len(unanswerable)}
                        ).decode(),
                        "results": orjson.dumps([r.model_dump() for r in results]).decode(),
                    },
                )
        return report

    def _relevant_chunks(self, chunk_sets: Sequence[UUID], example: EvaluationExample) -> set[UUID]:
        evidence = [_key(passage) for passage in example.relevant_evidence]
        with self.retrieval.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT chunk_id, text FROM chunks WHERE chunk_set_id = ANY(:sets) "
                    "AND (document_id = ANY(:documents) OR chunk_id = ANY(:chunks))"
                ),
                {
                    "sets": list(chunk_sets),
                    "documents": list(example.relevant_document_ids),
                    "chunks": list(example.relevant_chunk_ids),
                },
            ).all()
        explicit = set(example.relevant_chunk_ids)
        return {
            row.chunk_id
            for row in rows
            if row.chunk_id in explicit
            or not evidence
            or any(passage in _key(row.text) for passage in evidence)
        }

    def runs(self) -> list[dict[str, JsonValue]]:
        with self.retrieval.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT e.evaluation_run_id, e.dataset, e.dataset_sha256, e.fingerprint, "
                    "c.method, c.reranker, e.corpus_sha256, e.k, e.query_count, e.metrics, "
                    "e.created_at FROM evaluation_runs e JOIN retrieval_configurations c "
                    "USING (fingerprint) ORDER BY e.created_at, e.evaluation_run_id"
                )
            ).mappings()
            return [orjson.loads(orjson.dumps(dict(row), default=str)) for row in rows]


def _label(template: RetrievalRequest) -> str:
    return template.method + (f"+{template.reranker}" if template.reranker else "")


STANDARD_CONFIGURATIONS = (
    RetrievalRequest(query="-", method="bm25"),
    RetrievalRequest(query="-", method="vector"),
    RetrievalRequest(query="-", method="hybrid"),
    RetrievalRequest(query="-", method="hybrid", reranker="proximity"),
)


def format_reports(reports: Sequence[EvaluationReport]) -> str:
    header = (
        f"{'configuration':<20} {'R@k':>6} {'P@k':>6} {'MRR':>6} {'nDCG':>6} "
        f"{'docR@k':>7} {'docMRR':>7} {'ms':>7}"
    )
    lines = [header]
    for report in reports:
        m = report.metrics
        lines.append(
            f"{report.label:<20} {m['recall']:>6.3f} {m['precision']:>6.3f} {m['mrr']:>6.3f} "
            f"{m['ndcg']:>6.3f} {m['document_recall']:>7.3f} {m['document_mrr']:>7.3f} "
            f"{report.mean_latency_ms:>7.1f}"
        )
    return "\n".join(lines)
