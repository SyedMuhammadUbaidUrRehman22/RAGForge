"""BM25, vector, and hybrid retrieval with optional reranking, recorded for reproducibility.

The corpus of a query is one chunk set per active document: the chunk set of the
document's current version under the selected chunking configuration (by
default, the default chunking configuration). When several Silver artifacts of
that version were chunked with it, the most recent one is used. BM25 searches
the chunk sets with a lexical index; vector search the ones with an embedding set
for the model, through the model's Qdrant collection. Hybrid ranking fuses both
with reciprocal rank fusion, `sum(1 / (rrf_k + rank))`.

Every query records its configuration fingerprint, a digest of its corpus, and
its ranked hits, so a result can be traced to the exact chunk sets, models, and
parameters that produced it.
"""

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID, uuid4

import orjson
from opentelemetry.util.types import AttributeValue
from pydantic import BaseModel, Field, JsonValue
from qdrant_client import QdrantClient, models
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import RetrievalHit, RetrievalQuery, RetrievalRun
from ragforge.domain.errors import NotFoundError
from ragforge.domain.identity import configuration_fingerprint
from ragforge.embeddings.embedding_sets import model_fingerprint, model_identity
from ragforge.embeddings.models import EmbedderRegistry, EmbeddingModel
from ragforge.embeddings.models import default_registry as default_embedders
from ragforge.embeddings.serving import resolve_model
from ragforge.observability import observe_model, observe_vector, record_retrieval
from ragforge.observability.tracing import correlation_scope, current_correlation, span
from ragforge.processing.chunking import (
    DEFAULT_CHUNK_RULES,
    DEFAULT_TOKENIZER,
    ChunkingParameters,
    chunking_configuration,
)
from ragforge.processing.chunking import default_registry as default_chunkers
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER, Analyzer
from ragforge.retrieval.lexical import BM25Parameters, bm25_search
from ragforge.retrieval.rerankers import Reranker, RerankerInfo, RerankerRegistry
from ragforge.retrieval.rerankers import default_registry as default_rerankers
from ragforge.storage import qdrant
from ragforge.storage.database import make_engine

SCHEMA_VERSION = "1"
Method = Literal["bm25", "vector", "hybrid"]
FILTER_KEYS = frozenset({"document_ids"})
CURRENT_CHUNK_SETS = (
    "SELECT DISTINCT ON (s.version_id) s.chunk_set_id, s.document_id, s.version_id "
    "FROM chunk_sets s JOIN documents d ON d.document_id = s.document_id "
    "AND d.current_version_id = s.version_id AND d.lifecycle_state = 'active' "
    "JOIN normalized_documents n ON n.normalization_id = s.normalization_id "
    "WHERE s.fingerprint = :fingerprint "
    "AND (CAST(:documents AS uuid[]) IS NULL "
    "OR s.document_id = ANY(CAST(:documents AS uuid[]))) "
    "ORDER BY s.version_id, n.created_at DESC, n.normalization_id DESC"
)
"""The corpus of one chunking configuration: one chunk set per active document."""


def default_chunking_fingerprint() -> str:
    """Fingerprint of the configuration `ragforge chunk` uses without options."""

    configuration = chunking_configuration(
        default_chunkers().resolve(), DEFAULT_TOKENIZER, ChunkingParameters(), DEFAULT_CHUNK_RULES
    )
    return configuration_fingerprint(configuration)


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=10, gt=0, le=100)
    method: Method = "hybrid"
    reranker: str | None = Field(default=None, max_length=64, pattern=r"^[a-z0-9_-]+(@[0-9]+)?$")
    model: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-z0-9_-]+(@[0-9]+)?$",
        description="Embedding model for vector and hybrid retrieval; defaults to the serving one",
    )
    chunking_fingerprint: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
        description="Chunking configuration of the corpus; defaults to the default configuration",
    )
    filters: dict[str, Any] = Field(
        default_factory=dict, description='Supported: {"document_ids": [uuid, ...]}'
    )


class CorpusSummary(BaseModel):
    chunking_fingerprint: str
    chunk_sets: int
    lexical_chunk_sets: int
    vector_chunk_sets: int
    corpus_sha256: str


class RetrievedChunk(RetrievalHit):
    text: str
    title: str
    source_uri: str
    start_offset: int
    end_offset: int


class RetrievalResult(BaseModel):
    retrieval_run_id: UUID | None
    correlation_id: UUID
    fingerprint: str
    method: Method
    reranker: str | None
    model: str | None
    corpus: CorpusSummary
    duration_seconds: float
    hits: list[RetrievedChunk]


@dataclass(frozen=True)
class Corpus:
    chunking_fingerprint: str
    chunk_sets: tuple[UUID, ...]
    lexical: tuple[UUID, ...]
    vector: tuple[UUID, ...]

    @property
    def digest(self) -> str:
        payload = {
            "chunking_fingerprint": self.chunking_fingerprint,
            "chunk_sets": [str(c) for c in self.chunk_sets],
            "lexical": [str(c) for c in self.lexical],
            "vector": [str(c) for c in self.vector],
        }
        return hashlib.sha256(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)).hexdigest()

    def summary(self) -> CorpusSummary:
        return CorpusSummary(
            chunking_fingerprint=self.chunking_fingerprint,
            chunk_sets=len(self.chunk_sets),
            lexical_chunk_sets=len(self.lexical),
            vector_chunk_sets=len(self.vector),
            corpus_sha256=self.digest,
        )


@dataclass(frozen=True)
class Plan:
    """A resolved retrieval configuration."""

    method: Method
    model: EmbeddingModel | None
    model_id: UUID | None
    reranker: Reranker | None
    chunking_fingerprint: str
    configuration: dict[str, JsonValue]
    fingerprint: str


def reciprocal_rank_fusion(
    rankings: dict[str, Sequence[UUID]], k: int
) -> list[tuple[UUID, float, dict[str, int]]]:
    """Fuse rankings; ties by chunk ID. Returns (chunk, score, rank in each ranking)."""

    ranks: dict[UUID, dict[str, int]] = {}
    for name in sorted(rankings):
        for rank, chunk in enumerate(rankings[name], start=1):
            ranks.setdefault(chunk, {})[name] = rank
    fused = [
        (chunk, sum(1 / (k + rank) for rank in by_name.values()), by_name)
        for chunk, by_name in ranks.items()
    ]
    fused.sort(key=lambda item: (-item[1], str(item[0])))
    return fused


class RetrievalService:
    def __init__(
        self,
        engine: Engine,
        client: QdrantClient,
        settings: Settings,
        embedders: EmbedderRegistry | None = None,
        rerankers: RerankerRegistry | None = None,
        analyzer: Analyzer = DEFAULT_ANALYZER,
        bm25: BM25Parameters | None = None,
    ) -> None:
        self.engine = engine
        self.client = client
        self.settings = settings
        self.embedders = embedders or default_embedders(settings)
        self.rerankers = rerankers or default_rerankers(settings)
        self.analyzer = analyzer
        self.bm25 = bm25 or BM25Parameters()

    @classmethod
    def from_settings(cls, settings: Settings) -> "RetrievalService":
        return cls(
            make_engine(settings),
            qdrant.make_client(settings),
            settings,
        )

    def reranker_info(self) -> list[RerankerInfo]:
        return self.rerankers.describe()

    def plan(self, request: RetrievalRequest) -> Plan:
        """Resolve models and parameters into a fingerprinted configuration."""

        uses_vectors = request.method in ("vector", "hybrid")
        uses_bm25 = request.method in ("bm25", "hybrid")
        model = resolve_model(self.engine, self.embedders, request.model) if uses_vectors else None
        if model is None and request.model is not None:
            raise ValueError(f"method {request.method} does not use an embedding model")
        reranker = self.rerankers.resolve(request.reranker) if request.reranker else None
        chunking = request.chunking_fingerprint or default_chunking_fingerprint()
        configuration: dict[str, JsonValue] = {
            "schema_version": SCHEMA_VERSION,
            "method": request.method,
            "chunking_fingerprint": chunking,
            "candidate_depth": self.settings.retrieval_candidate_depth,
        }
        if uses_bm25:
            configuration["analyzer"] = self.analyzer.analyzer_version
            configuration["bm25"] = {"k1": self.bm25.k1, "b": self.bm25.b}
        if model is not None:
            configuration["model"] = model.model
            configuration["model_fingerprint"] = model_fingerprint(model)
        if request.method == "hybrid":
            configuration["rrf_k"] = self.settings.retrieval_rrf_k
        if reranker is not None:
            configuration["reranker"] = reranker.configuration()
            configuration["rerank_depth"] = self.settings.rerank_depth
        model_id = model_identity(model) if model else None
        return Plan(
            request.method,
            model,
            model_id,
            reranker,
            chunking,
            configuration,
            configuration_fingerprint(configuration),
        )

    def retrieve(
        self,
        request: RetrievalRequest,
        *,
        record: bool = True,
        correlation_id: UUID | None = None,
    ) -> RetrievalResult:
        correlation = correlation_id or current_correlation() or uuid4()
        attributes: dict[str, AttributeValue] = {
            "ragforge.method": request.method,
            "ragforge.limit": request.limit,
            "ragforge.reranked": request.reranker is not None,
            "ragforge.query_length": len(request.query),
        }
        with correlation_scope(correlation), span("retrieval.retrieve", attributes) as current:
            started = time.perf_counter()
            documents = self._document_filter(request.filters)
            plan = self.plan(request)
            with self.engine.connect() as connection:
                corpus = self.corpus(connection, plan, documents)
            ranked = self._rank(plan, corpus, request.query, request.limit)
            with self.engine.connect() as connection:
                hits = self._hydrate(connection, ranked)
            duration = time.perf_counter() - started
            run_id = None
            if record:
                run_id = uuid4()
                with self.engine.begin() as connection:
                    self._record(
                        connection, run_id, correlation, plan, corpus, request, hits, duration
                    )
            record_retrieval(plan.method, plan.reranker is not None, duration)
            current.set_attribute("ragforge.hits", len(hits))
            return RetrievalResult(
                retrieval_run_id=run_id,
                correlation_id=correlation,
                fingerprint=plan.fingerprint,
                method=plan.method,
                reranker=plan.reranker.reranker if plan.reranker else None,
                model=plan.model.model if plan.model else None,
                corpus=corpus.summary(),
                duration_seconds=duration,
                hits=hits,
            )

    @staticmethod
    def _document_filter(filters: dict[str, Any]) -> tuple[UUID, ...] | None:
        unknown = set(filters) - FILTER_KEYS
        if unknown:
            raise ValueError(f"unsupported filters: {', '.join(sorted(unknown))}")
        if "document_ids" not in filters:
            return None
        values = filters["document_ids"]
        if not isinstance(values, list) or not values:
            raise ValueError("document_ids must be a non-empty list of UUIDs")
        try:
            return tuple(sorted({UUID(str(value)) for value in values}))
        except ValueError as error:
            raise ValueError("document_ids must be a non-empty list of UUIDs") from error

    def corpus(
        self, connection: Connection, plan: Plan, documents: tuple[UUID, ...] | None = None
    ) -> Corpus:
        rows = connection.execute(
            text(
                "SELECT c.chunk_set_id, "
                "EXISTS (SELECT 1 FROM lexical_index_sets l WHERE l.chunk_set_id = c.chunk_set_id "
                "AND l.analyzer = :analyzer) AS lexical, "
                "EXISTS (SELECT 1 FROM embedding_sets e WHERE e.chunk_set_id = c.chunk_set_id "
                f"AND e.model_id = :model) AS vector FROM ({CURRENT_CHUNK_SETS}) c"
            ),
            {
                "analyzer": self.analyzer.analyzer_version,
                "model": plan.model_id,
                "fingerprint": plan.chunking_fingerprint,
                "documents": list(documents) if documents is not None else None,
            },
        ).all()
        rows = sorted(rows, key=lambda row: str(row.chunk_set_id))
        return Corpus(
            plan.chunking_fingerprint,
            tuple(row.chunk_set_id for row in rows),
            tuple(row.chunk_set_id for row in rows if row.lexical),
            tuple(row.chunk_set_id for row in rows if row.vector and plan.model_id),
        )

    def _rank(
        self, plan: Plan, corpus: Corpus, query: str, limit: int
    ) -> list[tuple[UUID, float, dict[str, int]]]:
        depth = max(limit, self.settings.retrieval_candidate_depth)
        if plan.reranker is not None:
            depth = max(depth, self.settings.rerank_depth)
        rankings: dict[str, list[tuple[UUID, float]]] = {}
        if plan.method in ("bm25", "hybrid"):
            with span("retrieval.lexical", {"ragforge.depth": depth}) as current:
                with self.engine.connect() as connection:
                    rankings["bm25"] = bm25_search(
                        connection, self.analyzer, self.bm25, corpus.lexical, query, depth
                    )
                current.set_attribute("ragforge.candidates", len(rankings["bm25"]))
        if plan.method in ("vector", "hybrid"):
            with span("retrieval.vector", {"ragforge.depth": depth}) as current:
                rankings["vector"] = self._vector_search(plan, corpus, query, depth)
                current.set_attribute("ragforge.candidates", len(rankings["vector"]))
        if plan.method == "hybrid":
            with span("retrieval.fusion", {"ragforge.rrf_k": self.settings.retrieval_rrf_k}):
                ranked = reciprocal_rank_fusion(
                    {name: [chunk for chunk, _ in ranking] for name, ranking in rankings.items()},
                    self.settings.retrieval_rrf_k,
                )
        else:
            [(name, ranking)] = rankings.items()
            ranked = [
                (chunk, score, {name: rank}) for rank, (chunk, score) in enumerate(ranking, start=1)
            ]
        if plan.reranker is not None:
            # Rerank at least `limit` candidates so reranking never shortens the result.
            candidates = ranked[: max(limit, self.settings.rerank_depth)]
            with span(
                "retrieval.rerank",
                {
                    "ragforge.reranker": plan.reranker.reranker,
                    "ragforge.candidates": len(candidates),
                },
            ):
                ranked = self._rerank(plan.reranker, query, candidates)
        return ranked[:limit]

    def _vector_search(
        self, plan: Plan, corpus: Corpus, query: str, limit: int
    ) -> list[tuple[UUID, float]]:
        assert plan.model is not None and plan.model_id is not None
        if not corpus.vector:
            return []
        name = qdrant.collection_name(
            self.settings.qdrant_collection_prefix, plan.model.model, plan.model_id
        )
        with observe_vector("collection_exists", name):
            exists = self.client.collection_exists(name)
        if not exists:
            return []
        condition = models.FieldCondition(
            key="chunk_set_id", match=models.MatchAny(any=[str(c) for c in corpus.vector])
        )
        with observe_model(plan.model.model, "embed_query", 1):
            vector = plan.model.embed_query(query)
        with observe_vector("query", name) as current:
            points = self.client.query_points(
                name,
                query=vector,
                query_filter=models.Filter(must=[condition]),
                limit=limit,
                with_payload=False,
            ).points
            current.set_attribute("ragforge.points", len(points))
        ranked = [(UUID(str(point.id)), float(point.score)) for point in points]
        ranked.sort(key=lambda item: (-item[1], str(item[0])))
        return ranked

    def _rerank(
        self, reranker: Reranker, query: str, ranked: list[tuple[UUID, float, dict[str, int]]]
    ) -> list[tuple[UUID, float, dict[str, int]]]:
        if not ranked:
            return ranked
        with self.engine.connect() as connection:
            rows = connection.execute(
                text("SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(:ids)"),
                {"ids": [chunk for chunk, _, _ in ranked]},
            )
            texts = {row.chunk_id: row.text for row in rows}
        with observe_model(reranker.reranker, "rerank", len(ranked)):
            scores = reranker.score(query, [texts[chunk] for chunk, _, _ in ranked])
        rescored = [
            (chunk, score, {**ranks, "first_stage": position})
            for position, ((chunk, _, ranks), score) in enumerate(
                zip(ranked, scores, strict=True), start=1
            )
        ]
        # Stable: equal reranker scores keep the first-stage order.
        rescored.sort(key=lambda item: -item[1])
        return rescored

    @staticmethod
    def _hydrate(
        connection: Connection, ranked: list[tuple[UUID, float, dict[str, int]]]
    ) -> list[RetrievedChunk]:
        if not ranked:
            return []
        rows = {
            row["chunk_id"]: row
            for row in connection.execute(
                text(
                    "SELECT c.chunk_id, c.document_id, c.version_id, c.text, c.start_offset, "
                    "c.end_offset, n.title, d.source_uri FROM chunks c "
                    "JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id "
                    "JOIN normalized_documents n ON n.normalization_id = s.normalization_id "
                    "JOIN documents d ON d.document_id = c.document_id "
                    "WHERE c.chunk_id = ANY(:ids)"
                ),
                {"ids": [chunk for chunk, _, _ in ranked]},
            ).mappings()
        }
        hits: list[RetrievedChunk] = []
        for chunk, score, ranks in ranked:
            row = rows.get(chunk)
            if row is None:  # an index point whose chunk no longer exists
                continue
            hits.append(
                RetrievedChunk(
                    rank=len(hits) + 1,
                    chunk_id=chunk,
                    document_id=row["document_id"],
                    version_id=row["version_id"],
                    score=score,
                    retriever_ranks=ranks,
                    text=row["text"],
                    title=row["title"],
                    source_uri=row["source_uri"],
                    start_offset=row["start_offset"],
                    end_offset=row["end_offset"],
                )
            )
        return hits

    @staticmethod
    def _record(
        connection: Connection,
        run_id: UUID,
        correlation: UUID,
        plan: Plan,
        corpus: Corpus,
        request: RetrievalRequest,
        hits: list[RetrievedChunk],
        duration: float,
    ) -> None:
        register_configuration(connection, plan)
        connection.execute(
            text(
                "INSERT INTO retrieval_runs (retrieval_run_id, correlation_id, fingerprint, "
                "query_text, query_limit, filters, corpus_sha256, chunk_set_count, "
                "duration_seconds) VALUES (:id, :correlation, :fingerprint, :query, :limit, "
                "CAST(:filters AS jsonb), :corpus, :sets, :duration)"
            ),
            {
                "id": run_id,
                "correlation": correlation,
                "fingerprint": plan.fingerprint,
                "query": request.query,
                "limit": request.limit,
                "filters": orjson.dumps(request.filters, default=str).decode(),
                "corpus": corpus.digest,
                "sets": len(corpus.chunk_sets),
                "duration": duration,
            },
        )
        if hits:
            connection.execute(
                text(
                    "INSERT INTO retrieval_hits (retrieval_run_id, rank, chunk_id, document_id, "
                    "version_id, score, retriever_ranks) VALUES (:run, :rank, :chunk, :document, "
                    ":version, :score, CAST(:ranks AS jsonb))"
                ),
                [
                    {
                        "run": run_id,
                        "rank": hit.rank,
                        "chunk": hit.chunk_id,
                        "document": hit.document_id,
                        "version": hit.version_id,
                        "score": hit.score,
                        "ranks": orjson.dumps(hit.retriever_ranks).decode(),
                    }
                    for hit in hits
                ],
            )

    def retrieval_run(self, retrieval_run: UUID) -> RetrievalRun:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text("SELECT * FROM retrieval_runs WHERE retrieval_run_id = :id"),
                    {"id": retrieval_run},
                )
                .mappings()
                .first()
            )
            if row is None:
                raise NotFoundError("Retrieval run", retrieval_run)
            hits = connection.execute(
                text(
                    "SELECT rank, chunk_id, document_id, version_id, score, retriever_ranks "
                    "FROM retrieval_hits WHERE retrieval_run_id = :id ORDER BY rank"
                ),
                {"id": retrieval_run},
            ).mappings()
            return RetrievalRun(
                retrieval_run_id=row["retrieval_run_id"],
                correlation_id=row["correlation_id"],
                fingerprint=row["fingerprint"],
                corpus_sha256=row["corpus_sha256"],
                chunk_set_count=row["chunk_set_count"],
                query=RetrievalQuery(
                    text=row["query_text"], limit=row["query_limit"], filters=row["filters"]
                ),
                hits=[RetrievalHit.model_validate(dict(hit)) for hit in hits],
                duration_seconds=row["duration_seconds"],
                created_at=row["created_at"],
            )


def register_configuration(connection: Connection, plan: Plan) -> None:
    connection.execute(
        text(
            "INSERT INTO retrieval_configurations (fingerprint, method, reranker, configuration) "
            "VALUES (:fingerprint, :method, :reranker, CAST(:configuration AS jsonb)) "
            "ON CONFLICT (fingerprint) DO NOTHING"
        ),
        {
            "fingerprint": plan.fingerprint,
            "method": plan.method,
            "reranker": plan.reranker.reranker if plan.reranker else None,
            "configuration": orjson.dumps(plan.configuration).decode(),
        },
    )
