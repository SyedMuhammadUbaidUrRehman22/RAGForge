"""Replace the serving embedding model by another one, with evidence and a way back.

A migration embeds the corpus with a candidate model, measures the candidate against the
incumbent, and then promotes it:

    building --evaluate--> evaluated --promote--> promoted --rollback--> rolled_back

An open migration (building or evaluated) can also be cancelled. One is open at a time.

- **Build.** Every chunk set of the corpus is embedded and indexed with the candidate, by
  the same services the pipeline uses. Vectors are keyed by model, and every model has a
  Qdrant collection of its own (ADR-011), so nothing of the incumbent is written. What to do
  is read from PostgreSQL, so a stopped build continues, and a repeated one does nothing.
- **Evaluate.** Both models answer the same questions over the same corpus with the same
  retrieval configurations. The result is stored as a report, passed or failed.
- **Promote.** Needs the latest report to have passed, and the candidate's index to cover the
  corpus. It appends to `serving_models`, which every process reads per request.
- **Rollback.** Serves the incumbent again at once, and then embeds with it what was ingested
  since the promotion.

The corpus is the one retrieval serves: the current version of every active document under
the default chunking configuration.
"""

import time
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID, uuid4

import orjson
import structlog
from pydantic import BaseModel, Field
from qdrant_client import models as qdrant_models
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import IntegrityError

from ragforge.domain.contracts import (
    ConfigurationComparison,
    MigrationReport,
    MigrationStatus,
    MigrationTransition,
    ModelMigration,
)
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.embeddings.embedding_sets import model_identity
from ragforge.embeddings.models import EmbeddingModel
from ragforge.embeddings.service import STAGE as EMBEDDING
from ragforge.embeddings.service import register_model
from ragforge.embeddings.serving import registered_model, serving_model
from ragforge.evaluation.retrieval import Dataset, EvaluationReport, RetrievalEvaluator
from ragforge.observability import observe_vector
from ragforge.observability.tracing import correlation_scope, current_correlation, span
from ragforge.orchestration.pipeline import Services
from ragforge.retrieval.service import (
    CURRENT_CHUNK_SETS,
    Corpus,
    RetrievalRequest,
    RetrievalService,
    default_chunking_fingerprint,
)

OPEN: tuple[MigrationStatus, ...] = ("building", "evaluated")
# bm25 uses no embedding model, so it cannot tell two of them apart.
CONFIGURATIONS = (
    RetrievalRequest(query="-", method="vector"),
    RetrievalRequest(query="-", method="hybrid"),
    RetrievalRequest(query="-", method="hybrid", reranker="proximity"),
)
GATED_METRICS = ("recall", "ndcg")
DEFAULT_MAX_REGRESSION = 0.02
MAX_CONSECUTIVE_FAILURES = 5
COUNT_BATCH = 1000
_ROUNDING = 1e-9
_SERVING_LOCK = (
    "SELECT pg_advisory_xact_lock("
    "hashtextextended('ragforge.serving_model:' || current_schema(), 0))"
)
_COVERAGE = f"""
SELECT c.chunk_set_id, c.document_id, e.embedding_set_id, e.vector_count, EXISTS (
    SELECT 1 FROM lineage_edges l WHERE l.parent_type = 'embedding_set'
        AND l.parent_id = CAST(e.embedding_set_id AS text)
        AND l.child_type = 'vector_collection' AND l.child_id = :collection
) AS indexed, EXISTS (
    SELECT 1 FROM quarantine_records q WHERE q.chunk_set_id = c.chunk_set_id
        AND q.stage = '{EMBEDDING}' AND q.fingerprint = :embedding
) AS quarantined
FROM ({CURRENT_CHUNK_SETS}) c
LEFT JOIN embedding_sets e ON e.chunk_set_id = c.chunk_set_id AND e.fingerprint = :embedding
ORDER BY c.document_id
"""
_MIGRATIONS = """
SELECT m.migration_id, m.status, m.incumbent_model_id, i.model AS incumbent_model,
    m.candidate_model_id, c.model AS candidate_model, m.promoted_report_id, m.created_at,
    m.updated_at
FROM model_migrations m
JOIN embedding_models i ON i.model_id = m.incumbent_model_id
JOIN embedding_models c ON c.model_id = m.candidate_model_id
"""
logger = structlog.get_logger()


class CoverageSummary(BaseModel):
    """How much of the corpus a model's index holds, counted in chunk sets (one per document)."""

    model: str
    chunk_sets: int
    indexed: int
    quarantined: int = Field(description="Rejected by the model's input or vector rules")
    pending: int


class BuildFailure(BaseModel):
    document_id: UUID
    chunk_set_id: UUID
    error_type: str


class BuildReport(BaseModel):
    """What one build did. Counts are chunk sets, except for vectors and points."""

    model: str
    built: int = 0
    quarantined: int = 0
    skipped: int = Field(default=0, description="Deleted while the build was running")
    failures: list[BuildFailure] = Field(default_factory=list)
    stopped_early: bool = Field(
        default=False, description="Several failed in a row, so the cause is probably shared"
    )
    vectors_generated: int = 0
    vectors_reused: int = 0
    points: int = 0
    seconds: float = 0.0
    coverage: CoverageSummary


class ServingChange(BaseModel):
    """A finished promotion or rollback.

    `catch_up` indexed what the new serving model lacked. `missing_points` is how many points
    its records promise and its collection does not hold; reconciliation restores them. It is
    None when the vector index did not answer. The switch itself has happened either way.
    """

    action: Literal["promotion", "rollback"]
    migration: ModelMigration
    serving_model: str
    previous_model: str
    corpus_changed_since_evaluation: bool | None = Field(
        default=None, description="Promotions only: the report measured a different corpus"
    )
    catch_up: BuildReport
    missing_points: int | None


class ModelOverview(BaseModel):
    model_id: UUID
    model: str
    provider: str
    dimension: int
    serving: bool
    registered: bool = Field(description="Whether this process can embed with it")
    collection: str
    coverage: CoverageSummary | None = None


@dataclass(frozen=True)
class _ChunkSet:
    chunk_set_id: UUID
    document_id: UUID
    vector_count: int
    state: Literal["indexed", "quarantined", "pending"]


@dataclass(frozen=True)
class _Coverage:
    model: str
    chunk_sets: tuple[_ChunkSet, ...]

    def of(self, state: str) -> list[_ChunkSet]:
        return [item for item in self.chunk_sets if item.state == state]

    def summary(self) -> CoverageSummary:
        return CoverageSummary(
            model=self.model,
            chunk_sets=len(self.chunk_sets),
            indexed=len(self.of("indexed")),
            quarantined=len(self.of("quarantined")),
            pending=len(self.of("pending")),
        )


def compare(
    incumbent: Sequence[EvaluationReport],
    candidate: Sequence[EvaluationReport],
    max_regression: float,
) -> tuple[list[ConfigurationComparison], list[str]]:
    """Pair two recorded evaluations by configuration, and list every regression too large."""

    comparisons: list[ConfigurationComparison] = []
    failures: list[str] = []
    for old, new in zip(incumbent, candidate, strict=True):
        assert old.evaluation_run_id is not None and new.evaluation_run_id is not None
        assert old.label == new.label
        before = {result.example_id: result.metrics["ndcg"] for result in old.results}
        after = {result.example_id: result.metrics["ndcg"] for result in new.results}
        changes = [after[question] - before[question] for question in before]
        better = sum(change > _ROUNDING for change in changes)
        worse = sum(change < -_ROUNDING for change in changes)
        comparisons.append(
            ConfigurationComparison(
                configuration=old.label,
                incumbent_evaluation_run_id=old.evaluation_run_id,
                candidate_evaluation_run_id=new.evaluation_run_id,
                incumbent=old.metrics,
                candidate=new.metrics,
                better=better,
                worse=worse,
                tied=len(changes) - better - worse,
            )
        )
        for metric in GATED_METRICS:
            loss = old.metrics[metric] - new.metrics[metric]
            if loss > max_regression + _ROUNDING:
                failures.append(
                    f"{old.label}: {metric}@{old.k} fell from {old.metrics[metric]:.4f} to "
                    f"{new.metrics[metric]:.4f}, more than the allowed {max_regression:g}"
                )
    return comparisons, failures


def format_report(report: MigrationReport) -> str:
    """The comparison as a table, with the verdict and its reasons."""

    lines = [
        f"{report.dataset}: {report.query_count} questions, k={report.k}, "
        f"{report.chunk_set_count} documents, corpus {report.corpus_sha256[:12]}",
        f"{'configuration':<20} {'metric':<8} {'incumbent':>9} {'candidate':>9} {'change':>8}",
    ]
    for item in report.comparisons:
        for metric in ("recall", "mrr", "ndcg"):
            old, new = item.incumbent[metric], item.candidate[metric]
            lines.append(
                f"{item.configuration:<20} {metric:<8} {old:>9.3f} {new:>9.3f} {new - old:>+8.3f}"
            )
        lines.append(
            f"{'':<20} questions: {item.better} better, {item.worse} worse, {item.tied} tied"
        )
    lines.append(
        f"report {report.report_id}: {'passed' if report.passed else 'FAILED'} "
        f"(allowed regression {report.max_regression:g})"
    )
    return "\n".join([*lines, *(f"  {failure}" for failure in report.failures)])


class ModelMigrations:
    def __init__(self, services: Services, retrieval: RetrievalService) -> None:
        self.services = services
        self.retrieval = retrieval

    @property
    def engine(self) -> Engine:
        return self.services.engine

    # Reading --------------------------------------------------------------------------------

    def migrations(self, limit: int = 50) -> list[ModelMigration]:
        """The latest migrations, newest first, without their reports and transitions."""

        with self.engine.connect() as connection:
            rows = connection.execute(
                text(f"{_MIGRATIONS} ORDER BY m.created_at DESC, m.migration_id LIMIT :limit"),
                {"limit": limit},
            ).mappings()
            return [ModelMigration.model_validate(dict(row)) for row in rows]

    def migration(self, migration: UUID) -> ModelMigration:
        with self.engine.connect() as connection:
            return _load(connection, migration)

    def open_migration(self) -> UUID:
        """The one migration that is being built or evaluated."""

        with self.engine.connect() as connection:
            found: UUID | None = connection.scalar(
                text("SELECT migration_id FROM model_migrations WHERE status = ANY(:open)"),
                {"open": list(OPEN)},
            )
        if found is None:
            raise ConflictError("no model migration is open; start one first")
        return found

    def latest_promotion(self) -> UUID:
        """The migration whose candidate serves now."""

        with self.engine.connect() as connection:
            found = _latest_promotion(connection)
        if found is None:
            raise ConflictError("no promotion is in effect, so there is nothing to roll back")
        return found

    def coverage(self, migration: UUID) -> dict[str, CoverageSummary]:
        """How complete the indexes of both models are."""

        record = self.migration(migration)
        return {
            role: self._coverage(self._model(model_id, name)).summary()
            for role, model_id, name in (
                ("incumbent", record.incumbent_model_id, record.incumbent_model),
                ("candidate", record.candidate_model_id, record.candidate_model),
            )
        }

    def models(self) -> list[ModelOverview]:
        """Every model that is registered here or was ever used, and what its index covers."""

        with self.engine.connect() as connection:
            serving = model_identity(serving_model(connection, self.services.embedding.registry))
            used = {
                row.model_id: row
                for row in connection.execute(
                    text("SELECT model_id, model, provider, dimension FROM embedding_models")
                )
            }
        registered = {model_identity(m): m for m in self.services.embedding.registry.models()}
        overview = []
        for model_id in used.keys() | registered.keys():
            source: Any = registered.get(model_id) or used[model_id]
            known = registered.get(model_id)
            overview.append(
                ModelOverview(
                    model_id=model_id,
                    model=source.model,
                    provider=source.provider,
                    dimension=source.dimension,
                    serving=model_id == serving,
                    registered=known is not None,
                    collection=self.services.indexing.collection(source.model, model_id),
                    coverage=self._coverage(known).summary() if known else None,
                )
            )
        return sorted(overview, key=lambda item: (not item.serving, item.model, item.model_id))

    # Transitions ----------------------------------------------------------------------------

    def start(
        self, candidate: str, note: str | None = None, correlation_id: UUID | None = None
    ) -> ModelMigration:
        """Open a migration from the serving model to `candidate`. Embeds nothing yet."""

        model = self.services.embedding.resolve(candidate)
        migration = uuid4()
        with self._operation("start", migration, correlation_id) as correlation:
            try:
                with self.engine.begin() as connection:
                    connection.execute(text(_SERVING_LOCK))
                    incumbent = serving_model(connection, self.services.embedding.registry)
                    if model_identity(incumbent) == model_identity(model):
                        raise ConflictError(f"{model.model} is the serving model already")
                    connection.execute(
                        text(
                            "INSERT INTO model_migrations (migration_id, incumbent_model_id, "
                            "candidate_model_id, status) VALUES (:id, :old, :new, 'building')"
                        ),
                        {
                            "id": migration,
                            "old": register_model(connection, incumbent),
                            "new": register_model(connection, model),
                        },
                    )
                    _transition(connection, migration, None, "building", correlation, note)
            except IntegrityError as error:
                if "uq_model_migrations_open" not in str(error.orig):
                    raise
                raise ConflictError(
                    "another model migration is open; promote or cancel it first"
                ) from error
        return self.migration(migration)

    def build(
        self,
        migration: UUID,
        *,
        documents: Iterable[UUID] | None = None,
        limit: int | None = None,
        correlation_id: UUID | None = None,
    ) -> BuildReport:
        """Embed and index with the candidate what its index lacks, at most `limit` chunk sets.

        `documents` restricts the build to a sample, for example to measure its speed. One
        chunk set that fails does not stop the others; a build can be repeated.
        """

        record = self._require(migration, OPEN)
        candidate = self._model(record.candidate_model_id, record.candidate_model)
        with self._operation("build", migration, correlation_id):
            return self._build(candidate, documents, limit)

    def evaluate(
        self,
        migration: UUID,
        dataset: Dataset,
        *,
        k: int = 10,
        max_regression: float = DEFAULT_MAX_REGRESSION,
        correlation_id: UUID | None = None,
    ) -> MigrationReport:
        """Measure both models on one dataset and one corpus, and store the comparison.

        The report passes when no configuration loses more than `max_regression` of recall@K
        or nDCG@K. A failed report is stored too. The latest report counts.
        """

        if not 0 <= max_regression <= 1:
            raise ValueError("max_regression must be between 0 and 1")
        record = self._require(migration, OPEN)
        incumbent = self._model(record.incumbent_model_id, record.incumbent_model)
        candidate = self._model(record.candidate_model_id, record.candidate_model)
        with self._operation("evaluate", migration, correlation_id) as correlation:
            for model in (incumbent, candidate):
                if pending := self._coverage(model).summary().pending:
                    raise ConflictError(
                        f"the index of {model.model} lacks {pending} chunk sets, so a comparison "
                        "would be unfair; build the candidate, or backfill the incumbent, first"
                    )
            before = self._corpora(incumbent, candidate)
            evaluator = RetrievalEvaluator(self.retrieval)
            old, new = (
                evaluator.evaluate(
                    dataset,
                    [c.model_copy(update={"model": model.model}) for c in CONFIGURATIONS],
                    k,
                )
                for model in (incumbent, candidate)
            )
            if self._corpora(incumbent, candidate) != before:
                raise ConflictError(
                    "documents changed during the evaluation, so the two models did not search "
                    "the same corpus; evaluate again"
                )
            comparisons, failures = compare(old, new, max_regression)
            report = uuid4()
            measured = before[1]
            with self.engine.begin() as connection:
                status = _locked(connection, migration, OPEN)
                self._store_report(
                    connection,
                    {
                        "report": report,
                        "migration": migration,
                        "dataset": dataset.name,
                        "dataset_sha": dataset.sha256,
                        "corpus": measured.digest,
                        "sets": len(measured.chunk_sets),
                        "queries": old[0].queries,
                        "k": k,
                        "regression": max_regression,
                        "passed": not failures,
                    },
                    comparisons,
                    failures,
                )
                _set_status(connection, migration, "evaluated")
                _transition(connection, migration, status, "evaluated", correlation, None, report)
            logger.info("model_migration_evaluated", passed=not failures, failures=len(failures))
        return next(r for r in self.migration(migration).reports if r.report_id == report)

    def promote(
        self,
        migration: UUID,
        note: str | None = None,
        *,
        accept_quarantined: bool = False,
        correlation_id: UUID | None = None,
    ) -> ServingChange:
        """Serve the candidate, when its latest report passed and its index is complete.

        Documents ingested since the build are indexed first. With `accept_quarantined`,
        documents whose text the candidate rejects lose vector search; BM25 still finds them.
        """

        record = self._require(migration, ("evaluated",))
        candidate = self._model(record.candidate_model_id, record.candidate_model)
        with self._operation("promote", migration, correlation_id) as correlation:
            _passing_report(record)  # before spending any time on the index
            self._build(candidate, None, None)
            if missing := self._missing_points(candidate):
                raise ConflictError(
                    f"the collection of {candidate.model} lacks {missing} points its records "
                    "promise; run `ragforge reconcile --check vectors --repair` first"
                )
            with self.engine.begin() as connection:
                connection.execute(text(_SERVING_LOCK))
                _locked(connection, migration, ("evaluated",))
                report = _passing_report(_load(connection, migration))
                incumbent = serving_model(connection, self.services.embedding.registry)
                if model_identity(incumbent) != record.incumbent_model_id:
                    raise ConflictError(
                        f"{record.incumbent_model} no longer serves, so its comparison with "
                        f"{candidate.model} decides nothing; cancel this migration and start again"
                    )
                covered = self._coverage(candidate, connection=connection).summary()
                if covered.pending or (covered.quarantined and not accept_quarantined):
                    raise ConflictError(
                        f"{candidate.model} does not cover the corpus: {covered.pending} chunk "
                        f"sets are not indexed and {covered.quarantined} are quarantined"
                    )
                changed = self._corpus(connection, candidate).digest != report.corpus_sha256
                _set_status(connection, migration, "promoted", report.report_id)
                _transition(
                    connection,
                    migration,
                    "evaluated",
                    "promoted",
                    correlation,
                    note,
                    report.report_id,
                )
                _serve(connection, record.candidate_model_id, migration, "promotion")
            logger.info("model_promoted", model=candidate.model, previous=incumbent.model)
            return self._served("promotion", migration, candidate, incumbent.model, changed)

    def rollback(
        self, migration: UUID, note: str, *, correlation_id: UUID | None = None
    ) -> ServingChange:
        """Serve the incumbent of the latest promotion again, then complete its index.

        The switch comes first and depends on nothing but PostgreSQL. Documents ingested
        since the promotion are missing from vector search until the catch-up reaches them.
        """

        if not note.strip():
            raise ValueError("say why the model is rolled back")
        record = self._require(migration, ("promoted",))
        incumbent = self._model(record.incumbent_model_id, record.incumbent_model)
        with self._operation("rollback", migration, correlation_id) as correlation:
            with self.engine.begin() as connection:
                connection.execute(text(_SERVING_LOCK))
                _locked(connection, migration, ("promoted",))
                if _latest_promotion(connection) != migration:
                    raise ConflictError("a later promotion is in effect; roll that one back first")
                _set_status(connection, migration, "rolled_back", record.promoted_report_id)
                _transition(connection, migration, "promoted", "rolled_back", correlation, note)
                _serve(connection, record.incumbent_model_id, migration, "rollback")
            logger.warning(
                "model_rolled_back", model=incumbent.model, previous=record.candidate_model
            )
            return self._served("rollback", migration, incumbent, record.candidate_model)

    def cancel(
        self, migration: UUID, note: str, *, correlation_id: UUID | None = None
    ) -> ModelMigration:
        """Give an open migration up. What was built stays, so a new attempt can reuse it."""

        if not note.strip():
            raise ValueError("say why the migration is cancelled")
        with (
            self._operation("cancel", migration, correlation_id) as correlation,
            self.engine.begin() as connection,
        ):
            status = _locked(connection, migration, OPEN)
            _set_status(connection, migration, "cancelled")
            _transition(connection, migration, status, "cancelled", correlation, note)
        return self.migration(migration)

    # Building -------------------------------------------------------------------------------

    def _build(
        self, model: EmbeddingModel, documents: Iterable[UUID] | None, limit: int | None
    ) -> BuildReport:
        started = time.perf_counter()
        wanted = None if documents is None else list(documents)
        before = self._coverage(model, wanted)
        report = BuildReport(model=model.model, coverage=before.summary())
        in_a_row = 0
        for item in before.of("pending")[:limit]:
            try:
                self._build_one(model, item.chunk_set_id, report)
                in_a_row = 0
            except ConflictError:
                report.skipped += 1
            except Exception as error:
                # The stage has recorded the failed run with its details.
                report.failures.append(
                    BuildFailure(
                        document_id=item.document_id,
                        chunk_set_id=item.chunk_set_id,
                        error_type=type(error).__name__,
                    )
                )
                in_a_row += 1
                if in_a_row >= MAX_CONSECUTIVE_FAILURES:
                    report.stopped_early = True
                    break
        report.coverage = self._coverage(model, wanted).summary()
        report.seconds = time.perf_counter() - started
        logger.info(
            "model_index_built",
            model=model.model,
            built=report.built,
            failed=len(report.failures),
            pending=report.coverage.pending,
        )
        return report

    def _build_one(self, model: EmbeddingModel, chunk_set: UUID, report: BuildReport) -> None:
        embedded = self.services.embedding.embed(chunk_set, model.model)
        if embedded.embedding_set_id is None:
            report.quarantined += 1
            return
        if embedded.outcome == "created":
            generated = embedded.new_vector_count or 0
            report.vectors_generated += generated
            report.vectors_reused += (embedded.vector_count or 0) - generated
        indexed = self.services.indexing.index(embedded.embedding_set_id)
        if indexed.outcome == "created":
            report.points += indexed.point_count
        report.built += 1

    def _coverage(
        self,
        model: EmbeddingModel,
        documents: list[UUID] | None = None,
        connection: Connection | None = None,
    ) -> _Coverage:
        if connection is None:
            with self.engine.connect() as opened:
                return self._coverage(model, documents, opened)
        rows = connection.execute(
            text(_COVERAGE),
            {
                "fingerprint": default_chunking_fingerprint(),
                "documents": documents,
                "collection": self._collection(model),
                "embedding": self.services.embedding.fingerprint(model),
            },
        ).all()
        return _Coverage(
            model.model,
            tuple(
                _ChunkSet(
                    row.chunk_set_id,
                    row.document_id,
                    row.vector_count or 0,
                    "indexed" if row.indexed else "quarantined" if row.quarantined else "pending",
                )
                for row in rows
            ),
        )

    def _missing_points(self, model: EmbeddingModel) -> int:
        """Points the records of a model promise that its collection does not hold."""

        indexed = self._coverage(model).of("indexed")
        if not indexed:
            return 0
        client, collection = self.services.indexing.client, self._collection(model)
        with observe_vector("collection_exists", collection):
            exists = client.collection_exists(collection)
        found = 0
        for start in range(0, len(indexed) if exists else 0, COUNT_BATCH):
            batch = [str(item.chunk_set_id) for item in indexed[start : start + COUNT_BATCH]]
            condition = qdrant_models.FieldCondition(
                key="chunk_set_id", match=qdrant_models.MatchAny(any=batch)
            )
            with observe_vector("count", collection):
                found += client.count(
                    collection, count_filter=qdrant_models.Filter(must=[condition]), exact=True
                ).count
        return sum(item.vector_count for item in indexed) - found

    def _served(
        self,
        action: Literal["promotion", "rollback"],
        migration: UUID,
        serving: EmbeddingModel,
        previous: str,
        corpus_changed: bool | None = None,
    ) -> ServingChange:
        """Index what the new serving model lacks. The switch is committed, so nothing the
        vector index does here may look like a failed promotion or rollback."""

        catch_up = self._build(serving, None, None)
        missing: int | None = None
        try:
            missing = self._missing_points(serving)
        except Exception as error:
            logger.warning("serving_index_unverified", error_type=type(error).__name__)
        return ServingChange(
            action=action,
            migration=self.migration(migration),
            serving_model=serving.model,
            previous_model=previous,
            corpus_changed_since_evaluation=corpus_changed,
            catch_up=catch_up,
            missing_points=missing,
        )

    # Helpers --------------------------------------------------------------------------------

    @contextmanager
    def _operation(self, name: str, migration: UUID, correlation_id: UUID | None) -> Iterator[UUID]:
        correlation = correlation_id or current_correlation() or uuid4()
        with (
            correlation_scope(correlation),
            span(f"model_migration.{name}", {"ragforge.migration_id": str(migration)}),
            structlog.contextvars.bound_contextvars(
                migration_id=str(migration), correlation_id=str(correlation)
            ),
        ):
            yield correlation

    def _collection(self, model: EmbeddingModel) -> str:
        return self.services.indexing.collection(model.model, model_identity(model))

    def _model(self, model_id: UUID, name: str) -> EmbeddingModel:
        return registered_model(self.services.embedding.registry, model_id, name)

    def _require(self, migration: UUID, allowed: tuple[MigrationStatus, ...]) -> ModelMigration:
        record = self.migration(migration)
        _check_status(record.status, allowed)
        return record

    def _corpus(self, connection: Connection, model: EmbeddingModel) -> Corpus:
        request = RetrievalRequest(query="-", method="hybrid", model=model.model)
        return self.retrieval.corpus(connection, self.retrieval.plan(request))

    def _corpora(self, incumbent: EmbeddingModel, candidate: EmbeddingModel) -> list[Corpus]:
        """What each model searches, read from one snapshot of the database."""

        with self.engine.connect().execution_options(
            isolation_level="REPEATABLE READ"
        ) as connection:
            return [self._corpus(connection, model) for model in (incumbent, candidate)]

    @staticmethod
    def _store_report(
        connection: Connection,
        values: dict[str, Any],
        comparisons: list[ConfigurationComparison],
        failures: list[str],
    ) -> None:
        connection.execute(
            text(
                "INSERT INTO model_migration_reports (report_id, migration_id, dataset, "
                "dataset_sha256, corpus_sha256, chunk_set_count, query_count, k, max_regression, "
                "passed, failures, comparisons) VALUES (:report, :migration, :dataset, "
                ":dataset_sha, :corpus, :sets, :queries, :k, :regression, :passed, "
                "CAST(:failures AS jsonb), CAST(:comparisons AS jsonb))"
            ),
            {
                **values,
                "failures": orjson.dumps(failures).decode(),
                "comparisons": orjson.dumps(
                    [item.model_dump(mode="json") for item in comparisons]
                ).decode(),
            },
        )
        connection.execute(
            text(
                "INSERT INTO model_migration_evaluations (report_id, configuration, role, "
                "evaluation_run_id) VALUES (:report, :configuration, :role, :run)"
            ),
            [
                {
                    "report": values["report"],
                    "configuration": item.configuration,
                    "role": role,
                    "run": run,
                }
                for item in comparisons
                for role, run in (
                    ("incumbent", item.incumbent_evaluation_run_id),
                    ("candidate", item.candidate_evaluation_run_id),
                )
            ],
        )


def _load(connection: Connection, migration: UUID) -> ModelMigration:
    parameters = {"id": migration}
    row = (
        connection.execute(text(f"{_MIGRATIONS} WHERE m.migration_id = :id"), parameters)
        .mappings()
        .first()
    )
    if row is None:
        raise NotFoundError("Model migration", migration)
    reports = connection.execute(
        text(
            "SELECT * FROM model_migration_reports WHERE migration_id = :id "
            "ORDER BY created_at, report_id"
        ),
        parameters,
    ).mappings()
    transitions = connection.execute(
        text(
            "SELECT * FROM model_migration_transitions WHERE migration_id = :id "
            "ORDER BY transition_id"
        ),
        parameters,
    ).mappings()
    return ModelMigration(
        **row,
        reports=[MigrationReport.model_validate(dict(report)) for report in reports],
        transitions=[MigrationTransition.model_validate(dict(step)) for step in transitions],
    )


def _check_status(status: MigrationStatus, allowed: tuple[MigrationStatus, ...]) -> None:
    if status not in allowed:
        raise ConflictError(
            f"the model migration is {status.replace('_', ' ')}; this needs one that is "
            f"{' or '.join(allowed)}"
        )


def _locked(
    connection: Connection, migration: UUID, allowed: tuple[MigrationStatus, ...]
) -> MigrationStatus:
    status: MigrationStatus | None = connection.scalar(
        text("SELECT status FROM model_migrations WHERE migration_id = :id FOR UPDATE"),
        {"id": migration},
    )
    if status is None:
        raise NotFoundError("Model migration", migration)
    _check_status(status, allowed)
    return status


def _passing_report(record: ModelMigration) -> MigrationReport:
    if not record.reports:
        raise ConflictError("the candidate was not evaluated; a promotion needs a stored report")
    latest = record.reports[-1]
    if not latest.passed:
        raise ConflictError(f"the latest report did not pass: {'; '.join(latest.failures)}")
    return latest


def _latest_promotion(connection: Connection) -> UUID | None:
    found: UUID | None = connection.scalar(
        text(
            "SELECT s.migration_id FROM serving_models s "
            "JOIN model_migrations m ON m.migration_id = s.migration_id "
            "WHERE s.reason = 'promotion' AND m.status = 'promoted' "
            "ORDER BY s.serving_id DESC LIMIT 1"
        )
    )
    return found


def _set_status(
    connection: Connection, migration: UUID, status: MigrationStatus, report: UUID | None = None
) -> None:
    connection.execute(
        text(
            "UPDATE model_migrations SET status = :status, promoted_report_id = :report, "
            "updated_at = now() WHERE migration_id = :id"
        ),
        {"id": migration, "status": status, "report": report},
    )


def _transition(
    connection: Connection,
    migration: UUID,
    from_status: MigrationStatus | None,
    to_status: MigrationStatus,
    correlation: UUID,
    note: str | None,
    report: UUID | None = None,
) -> None:
    connection.execute(
        text(
            "INSERT INTO model_migration_transitions (migration_id, from_status, to_status, "
            "report_id, correlation_id, note) VALUES (:id, :old, :new, :report, :correlation, "
            ":note)"
        ),
        {
            "id": migration,
            "old": from_status,
            "new": to_status,
            "report": report,
            "correlation": correlation,
            "note": note,
        },
    )


def _serve(connection: Connection, model: UUID, migration: UUID, reason: str) -> None:
    connection.execute(
        text(
            "INSERT INTO serving_models (model_id, migration_id, reason) "
            "VALUES (:model, :migration, :reason)"
        ),
        {"model": model, "migration": migration, "reason": reason},
    )
