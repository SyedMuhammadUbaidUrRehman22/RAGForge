"""M10 acceptance: a model migration never touches the incumbent index, needs evidence to be
promoted, and can be rolled back."""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import orjson
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.embeddings import HashingEmbedder, SubwordHashingEmbedder, model_identity
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.models import EmbedderRegistry
from ragforge.embeddings.service import EmbeddingService
from ragforge.evaluation.retrieval import Dataset, load_dataset
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.model_migration import MAX_CONSECUTIVE_FAILURES, ModelMigrations
from ragforge.orchestration.pipeline import DocumentPipeline, Services
from ragforge.orchestration.reconciliation import Reconciler
from ragforge.orchestration.sequential import build_files
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService

pytestmark = pytest.mark.integration

INCUMBENT, CANDIDATE = HashingEmbedder(), SubwordHashingEmbedder()
TOPICS = {
    "retries": "Transient connection failures are retried with exponential backoff.",
    "storage": "Bronze objects are immutable and keyed by the digest of their bytes.",
    "chunking": "The recursive chunker keeps whole paragraphs together when they fit.",
    "alerts": "An alert fires when the backlog of a stage does not drain for two hours.",
}
QUESTIONS = {
    "retries": "What happens after a transient connection failure?",
    "storage": "What are Bronze objects keyed by?",
    "chunking": "Does the chunker keep paragraphs together?",
    "alerts": "When does an alert fire for a backlog?",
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
def migrations(services: Services, retrieval: RetrievalService) -> ModelMigrations:
    return ModelMigrations(services, retrieval)


def write(root: Path, name: str, body: str) -> Path:
    path = root / f"{name}.md"
    path.write_text(f"# {name.title()}\n\n{body}\n", encoding="utf-8")
    return path


@pytest.fixture
def documents(tmp_path: Path, services: Services) -> dict[str, UUID]:
    paths = [write(tmp_path, name, body) for name, body in TOPICS.items()]
    return {
        name: UUID(build.document_id)
        for name, build in zip(TOPICS, build_files(services, paths), strict=True)
    }


@pytest.fixture
def dataset(tmp_path: Path, documents: dict[str, UUID]) -> Dataset:
    path = tmp_path / "questions.jsonl"
    path.write_bytes(
        b"\n".join(
            orjson.dumps(
                {
                    "id": name,
                    "question": QUESTIONS[name],
                    "documents": [f"{name}.md"],
                    "evidence": [TOPICS[name]],
                }
            )
            for name in TOPICS
        )
    )
    return load_dataset(path, tmp_path)


def collection(services: Services, model: Any) -> str:
    return services.indexing.collection(model.model, model_identity(model))


def points(services: Services, model: Any) -> dict[str, tuple[Any, ...]]:
    """Every point of a model's collection, with its vector and payload."""

    name = collection(services, model)
    if not services.indexing.client.collection_exists(name):
        return {}
    found, _ = services.indexing.client.scroll(
        name, limit=10_000, with_vectors=True, with_payload=True
    )
    return {str(p.id): (tuple(p.vector), orjson.dumps(p.payload)) for p in found}  # type: ignore[arg-type]


def rows(engine: Engine, sql: str, **parameters: Any) -> list[tuple[Any, ...]]:
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(text(sql), parameters)]


def served(retrieval: RetrievalService, query: str = "backoff") -> str | None:
    """The model a request that names none is answered with."""

    return retrieval.retrieve(RetrievalRequest(query=query, method="vector")).model


def promoted(migrations: ModelMigrations, dataset: Dataset) -> UUID:
    migration = migrations.start("subword-hashing").migration_id
    migrations.build(migration)
    # Four questions swing a metric by 0.25 each, and the verdict is not what is tested here.
    migrations.evaluate(migration, dataset, max_regression=1.0)
    migrations.promote(migration)
    return migration


# Lifecycle ----------------------------------------------------------------------------------


def test_migrate_promote_and_roll_back_without_touching_the_incumbent(
    tmp_path: Path,
    services: Services,
    retrieval: RetrievalService,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    vectors = (
        "SELECT text_sha256, vector_sha256, run_id, created_at FROM embedding_vectors "
        "WHERE model_id = :model ORDER BY 1"
    )
    before = points(services, INCUMBENT)
    stored = rows(services.engine, vectors, model=model_identity(INCUMBENT))
    assert len(before) == 4 and len(stored) == 4 and points(services, CANDIDATE) == {}

    started = migrations.start("subword-hashing", note="better recall?")
    assert (started.status, started.incumbent_model, started.candidate_model) == (
        "building",
        "hashing@1",
        "subword-hashing@1",
    )
    built = migrations.build(started.migration_id)
    assert (built.built, built.vectors_generated, built.points) == (4, 4, 4)
    assert (built.coverage.indexed, built.coverage.pending, built.failures) == (4, 0, [])
    assert served(retrieval) == "hashing@1"  # an index alone changes nothing

    report = migrations.evaluate(started.migration_id, dataset, k=3, max_regression=1.0)
    assert report.passed and report.query_count == 4 and report.chunk_set_count == 4
    assert [c.configuration for c in report.comparisons] == [
        "vector",
        "hybrid",
        "hybrid+proximity",
    ]
    # Both sides are ordinary recorded evaluations: one dataset, one corpus, one K, and
    # configurations that differ in the model only.
    linked = rows(
        services.engine,
        "SELECT l.configuration, l.role, e.dataset_sha256, e.corpus_sha256, e.k, "
        "c.configuration - 'model' - 'model_fingerprint', c.configuration ->> 'model' "
        "FROM model_migration_evaluations l JOIN evaluation_runs e USING (evaluation_run_id) "
        "JOIN retrieval_configurations c ON c.fingerprint = e.fingerprint "
        "WHERE l.report_id = :report ORDER BY 1, 2",
        report=report.report_id,
    )
    assert len(linked) == 6
    for candidate, incumbent in zip(linked[::2], linked[1::2], strict=True):
        assert candidate[2:6] == incumbent[2:6] and candidate[0] == incumbent[0]
        assert (candidate[6], incumbent[6]) == ("subword-hashing@1", "hashing@1")
    assert linked[0][2:5] == (dataset.sha256, report.corpus_sha256, 3)

    change = migrations.promote(started.migration_id, note="recall improved")
    assert (change.serving_model, change.previous_model) == ("subword-hashing@1", "hashing@1")
    assert change.corpus_changed_since_evaluation is False
    assert (change.catch_up.built, change.missing_points) == (0, 0)
    assert served(retrieval) == "subword-hashing@1"
    assert points(services, INCUMBENT) == before
    assert rows(services.engine, vectors, model=model_identity(INCUMBENT)) == stored

    # New work follows the serving model, and only it.
    late = write(tmp_path, "late", "This was ingested after the promotion.")
    [build] = build_files(services, [late])
    assert build.stages["indexing"] == "created"
    assert len(points(services, CANDIDATE)) == 5 and points(services, INCUMBENT) == before

    back = migrations.rollback(started.migration_id, note="latency")
    assert (back.serving_model, back.migration.status) == ("hashing@1", "rolled_back")
    assert (back.catch_up.built, back.catch_up.vectors_generated) == (1, 1)
    assert back.missing_points == 0 and served(retrieval, "promotion") == "hashing@1"
    after = points(services, INCUMBENT)
    assert len(after) == 5 and {key: after[key] for key in before} == before
    assert [(t.from_status, t.to_status, t.note) for t in back.migration.transitions] == [
        (None, "building", "better recall?"),
        ("building", "evaluated", None),
        ("evaluated", "promoted", "recall improved"),
        ("promoted", "rolled_back", "latency"),
    ]
    assert back.migration.promoted_report_id == report.report_id

    # A second attempt reuses every vector of the first.
    again = migrations.start("subword-hashing").migration_id
    with patch.object(SubwordHashingEmbedder, "embed_documents") as embed:
        repeated = migrations.build(again)
        embed.assert_not_called()
    assert (repeated.built, repeated.coverage.indexed) == (0, 5)


def test_documents_that_changed_after_the_evaluation_are_covered_by_the_promotion(
    tmp_path: Path,
    services: Services,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    migration = migrations.start("subword-hashing").migration_id
    migrations.build(migration)
    migrations.evaluate(migration, dataset, max_regression=1.0)
    write(tmp_path, "retries", "Failures are now retried with a fixed delay.")
    write(tmp_path, "extra", "A document nobody had evaluated.")
    build_files(services, [tmp_path / "retries.md", tmp_path / "extra.md"])
    assert migrations.coverage(migration)["candidate"].pending == 2

    change = migrations.promote(migration)
    assert change.corpus_changed_since_evaluation is True
    assert change.catch_up.coverage.indexed == 5 and change.catch_up.coverage.pending == 0


# Evidence -----------------------------------------------------------------------------------


def test_promotion_needs_the_latest_report_to_pass(
    migrations: ModelMigrations,
    retrieval: RetrievalService,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    migration = migrations.start("subword-hashing").migration_id
    migrations.build(migration)
    with pytest.raises(ConflictError, match="is building; this needs one that is evaluated"):
        migrations.promote(migration)

    # A candidate that ranks everything alike is worse, whatever the questions are.
    constant = [1.0] + [0.0] * (CANDIDATE.dimension - 1)
    with patch.object(SubwordHashingEmbedder, "embed_query", return_value=constant):
        failed = migrations.evaluate(migration, dataset, k=1, max_regression=0.0)
    assert not failed.passed and any("vector: recall@1 fell" in f for f in failed.failures)
    with pytest.raises(ConflictError, match="latest report did not pass: vector"):
        migrations.promote(migration)
    assert served(retrieval) == "hashing@1"

    passed = migrations.evaluate(migration, dataset, max_regression=1.0)
    record = migrations.migration(migration)
    assert [r.passed for r in record.reports] == [False, True]
    assert migrations.promote(migration).migration.promoted_report_id == passed.report_id


def test_the_database_itself_refuses_a_promotion_without_a_passing_report(
    services: Services,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    first = migrations.start("subword-hashing").migration_id
    migrations.build(first)
    other = migrations.evaluate(first, dataset, max_regression=1.0).report_id
    migrations.cancel(first, "try again")
    second = migrations.start("subword-hashing").migration_id
    constant = [1.0] + [0.0] * (CANDIDATE.dimension - 1)
    with patch.object(SubwordHashingEmbedder, "embed_query", return_value=constant):
        failed = migrations.evaluate(second, dataset, k=1, max_regression=0.0).report_id

    def force(report: UUID | None) -> None:
        with services.engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE model_migrations SET status = 'promoted', "
                    "promoted_report_id = :report WHERE migration_id = :id"
                ),
                {"report": report, "id": second},
            )

    for report, constraint in (
        (None, "ck_model_migrations_report"),
        (failed, "fk_model_migrations_passed_report"),
        (other, "fk_model_migrations_passed_report"),  # it passed, for another migration
    ):
        with pytest.raises(IntegrityError, match=constraint):
            force(report)
    with pytest.raises(IntegrityError, match="allowed"), services.engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO model_migration_transitions (migration_id, from_status, to_status, "
                "correlation_id) VALUES (:id, 'building', 'promoted', :id)"
            ),
            {"id": second},
        )


def test_an_evaluation_needs_complete_indexes_and_a_corpus_that_stands_still(
    tmp_path: Path,
    services: Services,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    migration = migrations.start("subword-hashing").migration_id
    migrations.build(migration, limit=3)
    with pytest.raises(ConflictError, match="subword-hashing@1 lacks 1 chunk sets"):
        migrations.evaluate(migration, dataset)
    migrations.build(migration)

    evaluate = migrations.retrieval.retrieve
    calls = []

    def ingest_meanwhile(*args: Any, **kwargs: Any) -> Any:
        if not calls:
            calls.append(1)
            services.ingestion.delete_document(documents["alerts"])
        return evaluate(*args, **kwargs)

    with (
        patch.object(migrations.retrieval, "retrieve", side_effect=ingest_meanwhile),
        pytest.raises(ConflictError, match="documents changed during the evaluation"),
    ):
        migrations.evaluate(migration, dataset)
    assert migrations.migration(migration).status == "building"
    assert migrations.migration(migration).reports == []


# Building -----------------------------------------------------------------------------------


def test_a_build_resumes_isolates_failures_and_stops_when_all_fail(
    migrations: ModelMigrations, documents: dict[str, UUID]
) -> None:
    migration = migrations.start("subword-hashing").migration_id
    trial = migrations.build(migration, documents=[documents["storage"]])
    assert (trial.built, trial.coverage.chunk_sets) == (1, 1)
    assert migrations.build(migration, limit=1).built == 1
    assert migrations.coverage(migration)["candidate"].pending == 2

    embed = SubwordHashingEmbedder.embed_documents
    seen: list[str] = []

    def fail_once(self: SubwordHashingEmbedder, texts: Sequence[str]) -> list[list[float]]:
        seen.extend(texts)
        if len(seen) == 1:
            raise RuntimeError("model defect")
        return embed(self, texts)

    with patch.object(SubwordHashingEmbedder, "embed_documents", fail_once):
        partly = migrations.build(migration)
    assert (partly.built, len(partly.failures), partly.coverage.pending) == (1, 1, 1)
    assert partly.failures[0].error_type == "RuntimeError" and not partly.stopped_early
    finished = migrations.build(migration)
    assert (finished.built, finished.coverage.pending) == (1, 0)


def test_a_build_gives_up_when_everything_fails(
    tmp_path: Path, services: Services, migrations: ModelMigrations
) -> None:
    count = MAX_CONSECUTIVE_FAILURES + 2
    build_files(services, [write(tmp_path, f"d{n}", f"Text {n}.") for n in range(count)])
    migration = migrations.start("subword-hashing").migration_id
    with patch.object(SubwordHashingEmbedder, "embed_documents", side_effect=RuntimeError):
        report = migrations.build(migration)
    assert report.stopped_early and len(report.failures) == MAX_CONSECUTIVE_FAILURES
    assert report.coverage.pending == count


# State --------------------------------------------------------------------------------------


def test_only_one_migration_is_open_and_requests_are_checked(
    migrations: ModelMigrations, documents: dict[str, UUID]
) -> None:
    with pytest.raises(ConflictError, match="no model migration is open"):
        migrations.open_migration()
    with pytest.raises(ConflictError, match="nothing to roll back"):
        migrations.latest_promotion()
    with pytest.raises(ConflictError, match="hashing@1 is the serving model already"):
        migrations.start("hashing")
    with pytest.raises(ValueError, match="unknown embedding model"):
        migrations.start("missing")
    with pytest.raises(NotFoundError, match="Model migration not found"):
        migrations.build(uuid4())
    first = migrations.start("subword-hashing").migration_id
    assert migrations.open_migration() == first
    with pytest.raises(ConflictError, match="another model migration is open"):
        migrations.start("subword-hashing")
    with pytest.raises(ValueError, match="say why"):
        migrations.cancel(first, " ")
    assert migrations.cancel(first, "changed plans").status == "cancelled"
    with pytest.raises(ConflictError, match="is cancelled"):
        migrations.build(first)
    second = migrations.start("subword-hashing").migration_id
    assert [m.migration_id for m in migrations.migrations()] == [second, first]


def test_rollbacks_undo_promotions_in_reverse_order(
    services: Services,
    retrieval: RetrievalService,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    first = promoted(migrations, dataset)
    second = migrations.start("hashing").migration_id
    migrations.evaluate(second, dataset, max_regression=1.0)
    migrations.promote(second)
    assert served(retrieval) == "hashing@1"
    with pytest.raises(ConflictError, match="roll that one back first"):
        migrations.rollback(first, "wrong one")
    migrations.rollback(migrations.latest_promotion(), "back to subword")
    assert served(retrieval) == "subword-hashing@1"
    migrations.rollback(migrations.latest_promotion(), "back to the start")
    assert served(retrieval) == "hashing@1"
    assert [
        r[0] for r in rows(services.engine, "SELECT reason FROM serving_models ORDER BY 1")
    ] == [
        "promotion",
        "promotion",
        "rollback",
        "rollback",
    ]


def test_a_rollback_invalidates_the_comparison_of_an_open_migration(
    migrations: ModelMigrations, documents: dict[str, UUID], dataset: Dataset
) -> None:
    first = promoted(migrations, dataset)
    second = migrations.start("hashing").migration_id
    migrations.evaluate(second, dataset, max_regression=1.0)
    migrations.rollback(first, "bad model")
    with pytest.raises(ConflictError, match="subword-hashing@1 no longer serves"):
        migrations.promote(second)


# Outages and mismatches ---------------------------------------------------------------------


def test_a_promotion_checks_the_index_itself(
    services: Services,
    migrations: ModelMigrations,
    retrieval: RetrievalService,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    migration = migrations.start("subword-hashing").migration_id
    migrations.build(migration)
    migrations.evaluate(migration, dataset, max_regression=1.0)
    services.indexing.client.delete_collection(collection(services, CANDIDATE))
    with pytest.raises(ConflictError, match="lacks 4 points"):
        migrations.promote(migration)
    assert served(retrieval) == "hashing@1"
    Reconciler(services, services.indexing.settings).reconcile(repair=True, checks=["vectors"])
    assert migrations.promote(migration).missing_points == 0


def test_a_rollback_switches_even_when_the_vector_index_is_down(
    tmp_path: Path,
    services: Services,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    migration = promoted(migrations, dataset)
    build_files(services, [write(tmp_path, "late", "Ingested after the promotion.")])
    down = ConnectionError("refused")
    with (
        patch.object(services.indexing.client, "collection_exists", side_effect=down),
        patch.object(services.indexing.client, "count", side_effect=down),
        patch.object(services.indexing, "sleep"),
    ):
        change = migrations.rollback(migration, "index outage")
    assert change.serving_model == "hashing@1" and change.missing_points is None
    assert len(change.catch_up.failures) == 1 and change.catch_up.coverage.pending == 1
    assert services.embedding.resolve(None).model == "hashing@1"
    # Nothing is lost: the ordinary backfill completes the index.
    DocumentPipeline(services).run(change.catch_up.failures[0].document_id)
    assert migrations.coverage(migration)["incumbent"].pending == 0


class LimitedEmbedder(SubwordHashingEmbedder):
    """Rejects long inputs, like a real model."""

    @property
    def max_input_tokens(self) -> int | None:
        return 32


def test_documents_the_candidate_rejects_must_be_accepted_explicitly(
    tmp_path: Path,
    services: Services,
    retrieval: RetrievalService,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    long = write(tmp_path, "long", "Word after word " * 20)
    build_files(services, [long])
    registry = EmbedderRegistry()
    registry.register(HashingEmbedder(), default=True)
    registry.register(LimitedEmbedder())
    services.embedding.registry = retrieval.embedders = registry
    migration = migrations.start("subword-hashing").migration_id
    built = migrations.build(migration)
    assert (built.built, built.quarantined, built.coverage.pending) == (4, 1, 0)
    migrations.evaluate(migration, dataset, max_regression=1.0)
    with pytest.raises(ConflictError, match="0 chunk sets are not indexed and 1 are quarantined"):
        migrations.promote(migration)
    change = migrations.promote(migration, accept_quarantined=True)
    assert change.serving_model == "subword-hashing@1"
    assert change.catch_up.coverage.quarantined == 1


def test_a_process_without_the_serving_model_refuses_instead_of_falling_back(
    services: Services,
    retrieval: RetrievalService,
    migrations: ModelMigrations,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    promoted(migrations, dataset)
    old_process = EmbedderRegistry()
    old_process.register(HashingEmbedder(), default=True)
    services.embedding.registry = retrieval.embedders = old_process
    with pytest.raises(ValueError, match=r"subword-hashing@1 \(.*\) is not registered"):
        served(retrieval)
    with pytest.raises(ValueError, match="is not registered"):
        DocumentPipeline(services).embed(documents["alerts"])
    # BM25 needs no model, and an explicit model is still an explicit choice.
    assert retrieval.retrieve(RetrievalRequest(query="backoff", method="bm25")).hits
    assert retrieval.retrieve(RetrievalRequest(query="backoff", model="hashing")).hits


# Adapters -----------------------------------------------------------------------------------


def test_the_api_runs_a_migration(
    tmp_path: Path,
    services: Services,
    retrieval: RetrievalService,
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    ingestion = services.ingestion
    ingestion.settings = ingestion.settings.model_copy(
        update={"evaluation_dataset": tmp_path / dataset.name, "state_metrics": False}
    )
    api = create_app(
        ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )
    correlation = str(uuid4())
    with TestClient(api) as client:
        assert (
            client.post("/models/embeddings/migrate", json={"candidate": "nope"}).status_code == 422
        )
        started = client.post(
            "/models/embeddings/migrate",
            json={"candidate": "subword-hashing", "note": "trial"},
            headers={"X-Correlation-ID": correlation},
        )
        assert started.status_code == 200, started.text
        base = f"/models/embeddings/migrations/{started.json()['migration_id']}"
        assert started.json()["transitions"][0]["correlation_id"] == correlation
        assert (
            client.post("/models/embeddings/migrate", json={"candidate": "hashing"}).status_code
            == 409
        )
        assert client.post(f"{base}/promote").status_code == 409
        assert client.post(f"{base}/build", json={"limit": 3}).json()["coverage"]["pending"] == 1
        assert client.post(f"{base}/build").json()["coverage"]["pending"] == 0
        report = client.post(f"{base}/evaluate", json={"max_regression": 1.0, "k": 5}).json()
        assert report["passed"] and report["k"] == 5
        assert client.post(f"{base}/promote").json()["serving_model"] == "subword-hashing@1"
        assert client.post("/retrieve", json={"query": "backoff"}).json()["model"] == (
            "subword-hashing@1"
        )
        first, second = client.get("/models/embeddings").json()
        assert (first["model"], first["serving"], first["coverage"]["indexed"]) == (
            "subword-hashing@1",
            True,
            4,
        )
        assert (second["model"], second["serving"]) == ("hashing@1", False)
        defaults = {m["model"]: m["default"] for m in client.get("/embedders").json()}
        assert defaults == {"hashing@1": False, "subword-hashing@1": True}
        assert client.post(f"{base}/rollback", json={}).status_code == 422
        assert client.post(f"{base}/rollback", json={"note": "x"}).json()["serving_model"] == (
            "hashing@1"
        )
        shown = client.get(base).json()
        assert shown["migration"]["status"] == "rolled_back"
        assert shown["coverage"]["candidate"]["indexed"] == 4
        assert [m["status"] for m in client.get("/models/embeddings/migrations").json()] == [
            "rolled_back"
        ]
        assert client.post(f"{base}/cancel", json={"note": "x"}).status_code == 409
        assert client.get(f"/models/embeddings/migrations/{uuid4()}").status_code == 404


@pytest.fixture
def run(services: Services) -> Iterator[Callable[..., Any]]:
    runner = CliRunner()
    with (
        patch("ragforge.cli.get_settings", return_value=services.indexing.settings),
        patch.object(Services, "from_settings", return_value=services),
        patch.object(Services, "close"),
    ):
        yield lambda *arguments: runner.invoke(app, ["models", *map(str, arguments)])


def test_the_cli_runs_a_migration(
    tmp_path: Path,
    run: Callable[..., Any],
    documents: dict[str, UUID],
    dataset: Dataset,
) -> None:
    questions = tmp_path / dataset.name
    refused = run("build")
    assert refused.exit_code == 2 and "no model migration is open" in refused.output
    assert run("migrate", "subword-hashing").exit_code == 0
    unbuilt = run("evaluate", questions, "--root", tmp_path)
    assert unbuilt.exit_code == 2 and "lacks 4 chunk sets" in unbuilt.output
    assert '"built":4' in run("build").output
    evaluated = run("evaluate", questions, "--root", tmp_path, "--max-regression", 1)
    assert evaluated.exit_code == 0, evaluated.output
    assert "hybrid+proximity" in evaluated.output and ": passed" in evaluated.output
    promoted_ = run("promote", "--note", "good")
    assert promoted_.exit_code == 0 and "warning" not in promoted_.output
    listed = [orjson.loads(line) for line in run("list").output.splitlines() if line[0] == "{"]
    assert [m["model"] for m in listed if m["serving"]] == ["subword-hashing@1"]
    assert run("rollback").exit_code == 2  # a reason is required
    assert run("rollback", "--note", "slow").exit_code == 0
    [line] = [x for x in run("migrations").output.splitlines() if x[0] == "{"]
    migration = orjson.loads(line)
    assert migration["status"] == "rolled_back"
    shown = orjson.loads(run("show", migration["migration_id"]).output.splitlines()[-1])
    assert len(shown["transitions"]) == 4 and shown["coverage"]["incumbent"]["pending"] == 0
    assert run("cancel", "--note", "x").exit_code == 2
