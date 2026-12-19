"""M6 acceptance: resumable stages, safe backfills, run history, and reconciliation."""

from collections.abc import Iterator
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from qdrant_client import models
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.history import RunHistory
from ragforge.orchestration.pipeline import STAGES, DocumentPipeline, Services
from ragforge.orchestration.reconciliation import Reconciler
from ragforge.orchestration.sequential import build_files
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.objects import split_uri

pytestmark = pytest.mark.integration

DOCUMENTS = {
    "alpha.md": "# Alpha\n\nCheckpoints let a resumed pipeline skip finished stages.\n",
    "beta.md": "# Beta\n\nBackfills replay a partition without duplicating outputs.\n",
    "gamma.md": "# Gamma\n\nReconciliation compares PostgreSQL with the derived stores.\n",
    "delta.md": "# Delta\n\nDeleted documents must leave no searchable vectors behind.\n",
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
def files(tmp_path: Path) -> dict[str, Path]:
    paths = {}
    for name, body in DOCUMENTS.items():
        paths[name] = tmp_path / name
        paths[name].write_text(body)
    return paths


@pytest.fixture
def reconciler(services: Services) -> Reconciler:
    # The indexing settings carry the test's Qdrant collection prefix.
    return Reconciler(services, services.indexing.settings, sleep=lambda _: None)


def run_ids(engine: Engine, stage: str | None = None) -> set[UUID]:
    with engine.connect() as connection:
        return set(
            connection.scalars(
                text(
                    "SELECT run_id FROM pipeline_runs "
                    "WHERE CAST(:stage AS text) IS NULL OR stage = :stage"
                ),
                {"stage": stage},
            )
        )


def stages_of(engine: Engine, runs: set[UUID]) -> list[str]:
    with engine.connect() as connection:
        return sorted(
            connection.scalars(
                text("SELECT stage FROM pipeline_runs WHERE run_id = ANY(CAST(:ids AS uuid[]))"),
                {"ids": list(runs)},
            )
        )


def collection_of(services: Services) -> str:
    with services.engine.connect() as connection:
        [(model, model_id)] = connection.execute(
            text("SELECT model, model_id FROM embedding_models")
        ).all()
    return services.indexing.collection(model, model_id)


def points_by_document(services: Services, collection: str) -> dict[UUID, list[models.Record]]:
    grouped: dict[UUID, list[models.Record]] = {}
    points, _ = services.indexing.client.scroll(
        collection, limit=10_000, with_payload=True, with_vectors=True
    )
    for point in points:
        payload = point.payload or {}
        if "document_id" in payload:
            grouped.setdefault(UUID(payload["document_id"]), []).append(point)
    return grouped


def remove_object(services: Services, uri: str) -> None:
    bucket, key = split_uri(uri)
    services.ingestion.objects.remove_object(bucket, key)


def scalar(engine: Engine, sql: str, **parameters: Any) -> Any:
    with engine.connect() as connection:
        return connection.scalar(text(sql), parameters)


@pytest.fixture
def cli(services: Services) -> Iterator[CliRunner]:
    settings = services.indexing.settings
    with (
        patch("ragforge.cli.get_settings", return_value=settings),
        patch.object(Services, "from_settings", return_value=services),
        patch.object(Services, "close"),
        patch("sqlalchemy.create_engine", return_value=services.engine),
        patch.object(services.engine, "dispose"),
    ):
        yield CliRunner()


# Migration ------------------------------------------------------------------------------


def test_orchestration_migration_backfills_stage_downgrades_and_reapplies(
    database: Engine,
) -> None:
    run, attempt = uuid4(), uuid4()
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0006")
        assert not inspect(connection).has_table("reconciliation_reports")
        assert "stage" not in {c["name"] for c in inspect(connection).get_columns("pipeline_runs")}
        connection.execute(
            text(
                "INSERT INTO pipeline_runs (run_id, correlation_id, status) "
                "VALUES (:run, :run, 'succeeded')"
            ),
            {"run": run},
        )
        connection.execute(
            text(
                "INSERT INTO stage_attempts (attempt_id, run_id, stage, attempt_number, status) "
                "VALUES (:attempt, :run, 'chunking', 1, 'succeeded')"
            ),
            {"attempt": attempt, "run": run},
        )
        command.upgrade(config, "head")
        columns = {c["name"] for c in inspect(connection).get_columns("pipeline_runs")}
        assert {"stage", "document_id", "input_type", "input_id"} <= columns
        assert inspect(connection).has_table("reconciliation_reports")
    # Runs recorded before 0007 get their stage from their first attempt.
    assert scalar(database, "SELECT stage FROM pipeline_runs WHERE run_id = :r", r=run) == (
        "chunking"
    )
    history = RunHistory(database)
    assert history.run(run).stage == "chunking" and history.run(run).input_id is None

    with pytest.raises(IntegrityError), database.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO pipeline_runs (run_id, correlation_id, status, input_type) "
                "VALUES (:id, :id, 'running', 'version')"
            ),
            {"id": uuid4()},
        )
    with database.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO pipeline_runs (run_id, correlation_id, status, stage, input_type, "
                "input_id) VALUES (:id, :id, 'succeeded', 'chunking', 'normalization', 'x')"
            ),
            {"id": uuid4()},
        )
    # Run subjects are evidence for failure history; the downgrade refuses to drop them.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0006")


# Resume ---------------------------------------------------------------------------------


def test_a_failed_stage_resumes_without_repeating_finished_work(
    files: dict[str, Path], services: Services
) -> None:
    engine, history = services.engine, RunHistory(services.engine)
    document = services.ingestion.ingest_file(files["alpha.md"]).document_id
    pipeline = DocumentPipeline(services)
    client = services.indexing.client

    for _ in range(2):
        with (
            patch.object(client, "upsert", side_effect=ValueError("rejected by test")),
            pytest.raises(ValueError),
        ):
            pipeline.run(document, STAGES[1:])
    [failure] = history.failures()
    assert (failure.stage, failure.input_type, failure.document_id) == (
        "indexing",
        "embedding_set",
        document,
    )
    assert (failure.run_count, failure.attempt_count, failure.latest_status) == (2, 2, "failed")
    assert failure.error_type == "ValueError" and "rejected" not in (failure.error_message or "")
    assert failure.first_failed_at < failure.last_failed_at
    status = pipeline.status(document)
    assert [stage.state for stage in status.stages] == ["done"] * 5 + ["pending"]
    assert not status.complete

    before = run_ids(engine)
    with (
        patch.object(NormalizationService, "normalize") as normalize,
        patch.object(ChunkingService, "chunk") as chunk,
        patch.object(LexicalIndexService, "index") as lexical,
        patch.object(EmbeddingService, "embed") as embed,
        patch.object(services.ingestion.objects, "get_object") as read_object,
    ):
        reports = pipeline.run(document, STAGES[1:])
    for mock in (normalize, chunk, lexical, embed, read_object):
        mock.assert_not_called()
    assert [(r.stage, r.status) for r in reports] == [
        ("normalization", "unchanged"),
        ("chunking", "unchanged"),
        ("lexical_indexing", "unchanged"),
        ("embedding", "unchanged"),
        ("indexing", "created"),
    ]
    assert [r.run_id for r in reports[:4]] == [None] * 4
    assert stages_of(engine, run_ids(engine) - before) == ["indexing"]
    assert pipeline.status(document).complete

    # The failure is resolved but keeps its history.
    assert history.failures() == []
    [resolved] = history.failures(include_resolved=True)
    assert (resolved.latest_status, resolved.attempt_count) == ("succeeded", 2)
    runs = history.runs(document_id=document, stage="indexing")
    assert [run.status for run in runs] == ["succeeded", "failed", "failed"]
    assert runs[1].attempts[0].error_type == "ValueError"


def test_dagster_assets_retry_resume_and_skip_finished_stages(
    files: dict[str, Path], services: Services
) -> None:
    dg = pytest.importorskip("dagster")
    from ragforge.orchestration import definitions

    document = str(services.ingestion.ingest_file(files["beta.md"]).document_id)
    instance = dg.DagsterInstance.ephemeral()
    instance.add_dynamic_partitions("documents", [document])
    platform = definitions.Platform(services, services.indexing.settings)
    assets = definitions.document_assets(dg.RetryPolicy(max_retries=1))
    processing = [key for key in definitions.ASSET_STAGES if key != "bronze_document"]

    def materialize() -> Any:
        return dg.materialize(
            assets,
            selection=processing,
            partition_key=document,
            instance=instance,
            resources={definitions.RESOURCE: platform},
            raise_on_error=False,
        )

    before = run_ids(services.engine)
    with patch.object(services.indexing.client, "upsert", side_effect=ConnectionError("down")):
        failed = materialize()
    assert not failed.success
    materialized = {e.asset_key.to_user_string() for e in failed.get_asset_materialization_events()}
    assert materialized == set(processing) - {"vector_index"}
    # The stage retried itself, then Dagster retried the step once: two indexing runs.
    indexing_runs = run_ids(services.engine, "indexing")
    assert len(indexing_runs) == 2
    attempts = scalar(
        services.engine,
        "SELECT count(*) FROM stage_attempts WHERE run_id = ANY(CAST(:ids AS uuid[]))",
        ids=list(indexing_runs),
    )
    assert attempts == 2 * services.indexing.settings.indexing_max_attempts
    correlation = RunHistory(services.engine).run(next(iter(indexing_runs))).correlation_id
    assert str(correlation) == failed.run_id

    finished = run_ids(services.engine)
    resumed = materialize()
    assert resumed.success
    events = {
        e.asset_key.to_user_string(): e.materialization.metadata
        for e in resumed.get_asset_materialization_events()
    }
    assert set(events) == set(processing)
    assert events["vector_index"]["status"].value == "created"
    assert all(events[key]["status"].value == "unchanged" for key in processing[:-1])
    assert "run_id" not in events["silver_document"]
    assert stages_of(services.engine, run_ids(services.engine) - finished) == ["indexing"]
    assert len(run_ids(services.engine) - before) == 4 + 2 + 1

    # A deleted document yields observations, not materializations, so nothing runs downstream.
    services.ingestion.delete_document(UUID(document))
    skipped = materialize()
    assert skipped.success and not skipped.get_asset_materialization_events()


# Backfills ------------------------------------------------------------------------------


def test_document_and_date_backfills_are_safe_to_repeat(
    files: dict[str, Path], services: Services, cli: CliRunner
) -> None:
    alpha = services.ingestion.ingest_file(files["alpha.md"]).document_id
    beta = services.ingestion.ingest_file(files["beta.md"]).document_id
    engine = services.engine
    client = TestClient(create_app(*_app_services(services)))
    with client:
        first = client.post(f"/documents/{alpha}/pipeline")
        again = client.post(f"/documents/{alpha}/pipeline", json={"stages": ["chunking"]})
        status = client.get(f"/documents/{alpha}/pipeline")
        bad = client.post(f"/documents/{alpha}/pipeline", json={"stages": ["magic"]})
        missing = client.get(f"/documents/{uuid4()}/pipeline")
    assert first.status_code == 200, first.text
    assert [r["status"] for r in first.json()] == ["unchanged"] + ["created"] * 5
    assert again.json()[0]["status"] == "unchanged" and again.json()[0]["run_id"] is None
    assert status.json()["complete"] is True
    assert (bad.status_code, missing.status_code) == (422, 404)

    today = datetime.now(UTC).date().isoformat()
    before = run_ids(engine)
    dated = cli.invoke(app, ["backfill", "--date", today])
    assert dated.exit_code == 0, dated.output
    assert dated.output.count('"status":"created"') == 5  # beta only
    assert dated.output.count('"status":"unchanged"') == 5  # alpha, from checkpoints
    assert stages_of(engine, run_ids(engine) - before).count("indexing") == 1

    repeated = run_ids(engine)
    for args in (["backfill", "--date", today], ["backfill", str(alpha), str(beta)]):
        replay = cli.invoke(app, args)
        assert replay.exit_code == 0 and '"status":"created"' not in replay.output
    assert run_ids(engine) == repeated

    every = cli.invoke(app, ["backfill", "--all", "--stage", "indexing"])
    assert every.exit_code == 0 and every.output.count('"stage":"indexing"') == 2
    empty = cli.invoke(app, ["backfill", "--date", "2000-01-01"])
    assert empty.exit_code == 0 and empty.output == ""
    for args, message in (
        (["backfill"], "give document IDs"),
        (["backfill", "--all", "--stage", "magic"], "unknown stages"),
        (["backfill", "--date", "yesterday"], "error"),
    ):
        refused = cli.invoke(app, args)
        assert refused.exit_code == 2 and message in refused.output
    shown = cli.invoke(app, ["status", str(beta)])
    assert shown.exit_code == 0 and '"complete":true' in shown.output


def test_dagster_date_backfill_and_sensor_are_idempotent(
    files: dict[str, Path], services: Services
) -> None:
    dg = pytest.importorskip("dagster")
    from ragforge.orchestration import definitions

    documents = {
        str(services.ingestion.ingest_file(files[name]).document_id)
        for name in ("alpha.md", "gamma.md")
    }
    instance = dg.DagsterInstance.ephemeral()
    platform = definitions.Platform(services, services.indexing.settings)
    defs = definitions.build_definitions(
        services.indexing.settings, resources={definitions.RESOURCE: platform}
    )

    # The sensor registers partitions, emits Bronze events, and requests one run each.
    context = dg.build_sensor_context(instance=instance, resources={definitions.RESOURCE: platform})
    tick = definitions.document_sensor(context)
    assert {request.partition_key for request in tick.run_requests} == documents
    assert set(tick.dynamic_partitions_requests[0].partition_keys) == documents
    quiet = definitions.document_sensor(
        dg.build_sensor_context(
            instance=instance, resources={definitions.RESOURCE: platform}, cursor=tick.cursor
        )
    )
    assert not quiet.run_requests

    # A day's partition exists once the day is over, so these were ingested yesterday.
    day = datetime.now(UTC).date() - timedelta(days=1)
    yesterday = day.isoformat()

    def ingested_yesterday() -> None:
        with services.engine.begin() as connection:
            connection.execute(
                text("UPDATE document_versions SET created_at = :at"),
                {"at": datetime.combine(day, time(12), UTC)},
            )

    ingested_yesterday()
    job = defs.resolve_job_def("date_backfill_job")
    before = run_ids(services.engine)
    first = job.execute_in_process(instance=instance, partition_key=yesterday)
    assert first.success
    created = {
        (e.asset_key.to_user_string(), e.partition)
        for e in first.get_asset_materialization_events()
    }
    assert len(created) == 2 * 5 and {partition for _, partition in created} == documents
    assert set(instance.get_dynamic_partitions("documents")) == documents
    after_first = run_ids(services.engine)
    assert len(after_first - before) == 2 * 5

    second = job.execute_in_process(instance=instance, partition_key=yesterday)
    assert second.success and not second.get_asset_materialization_events()
    assert run_ids(services.engine) == after_first

    # A failing document fails the partition after the others finished.
    beta = services.ingestion.ingest_file(files["beta.md"]).document_id
    ingested_yesterday()
    with patch.object(services.indexing.client, "upsert", side_effect=ValueError("bad")):
        failed = job.execute_in_process(
            instance=instance, partition_key=yesterday, raise_on_error=False
        )
    assert not failed.success
    [failure] = RunHistory(services.engine).failures()
    assert (failure.document_id, failure.stage) == (beta, "indexing")


# Reconciliation -------------------------------------------------------------------------


def test_reconciliation_detects_and_repairs_deliberate_drift(
    files: dict[str, Path], services: Services, reconciler: Reconciler, cli: CliRunner
) -> None:
    builds = build_files(services, list(files.values()))
    ids = {Path(b.path).name: UUID(b.document_id) for b in builds}
    alpha, beta, gamma, delta = (ids[name] for name in DOCUMENTS)
    engine, qdrant = services.engine, services.indexing.client
    collection = collection_of(services)
    assert reconciler.reconcile().clean

    points = points_by_document(services, collection)
    template = points[alpha][0]
    # Vector drift: missing, altered, foreign, and orphaned points.
    qdrant.delete(
        collection,
        points_selector=models.PointIdsList(points=[points[alpha][0].id]),
        wait=True,
    )
    qdrant.set_payload(
        collection, {"text_sha256": "0" * 64}, points=[points[beta][0].id], wait=True
    )
    gamma_set = (points[gamma][0].payload or {})["chunk_set_id"]
    bogus = [
        models.PointStruct(
            id=str(uuid4()), vector=template.vector, payload={"chunk_set_id": gamma_set}
        ),
        models.PointStruct(
            id=str(uuid4()), vector=template.vector, payload={"chunk_set_id": str(uuid4())}
        ),
    ]
    qdrant.upsert(collection, points=bogus, wait=True)
    # Deleting a document leaves its points behind until reconciliation purges them.
    services.ingestion.delete_document(delta)
    # Object drift: a missing Silver artifact and a missing Bronze object.
    remove_object(
        services,
        scalar(
            engine, "SELECT storage_uri FROM normalized_documents WHERE document_id = :d", d=alpha
        ),
    )
    remove_object(
        services,
        scalar(engine, "SELECT storage_uri FROM document_versions WHERE document_id = :d", d=beta),
    )
    # Postings drift: texts dropped from the lexical index.
    with engine.begin() as connection:
        connection.execute(
            text(
                "DELETE FROM lexical_texts WHERE text_sha256 IN "
                "(SELECT text_sha256 FROM chunks WHERE chunk_set_id = CAST(:s AS uuid))"
            ),
            {"s": gamma_set},
        )
        # A crashed run left 'running' a day ago, and one still genuinely in flight.
        for age, run in (("1 day", uuid4()), ("1 second", uuid4())):
            connection.execute(
                text(
                    "INSERT INTO pipeline_runs (run_id, correlation_id, status, started_at, "
                    "stage, document_id, input_type, input_id) VALUES (:r, :r, 'running', "
                    "now() - CAST(:age AS interval), 'chunking', :d, 'normalization', :i)"
                ),
                {"r": run, "age": age, "d": gamma, "i": str(run)},
            )
            connection.execute(
                text(
                    "INSERT INTO stage_attempts (attempt_id, run_id, stage, attempt_number, "
                    "status, started_at) VALUES (:a, :r, 'chunking', 1, 'running', "
                    "now() - CAST(:age AS interval))"
                ),
                {"a": uuid4(), "r": run, "age": age},
            )
    expected = {
        "abandoned_run": 1,
        "missing_object": 2,
        "missing_lexical_texts": 1,
        "missing_points": 1,
        "mismatched_points": 1,
        "unexpected_points": 1,
        "unknown_points": 1,
        "stale_points": 1,
    }
    point_count = qdrant.count(collection, exact=True).count

    found = reconciler.reconcile()
    kinds: dict[str, int] = {}
    for finding in found.findings:
        kinds[finding.kind] = kinds.get(finding.kind, 0) + 1
    assert kinds == expected, found.findings
    assert found.repaired_count == 0 and all(f.repairable for f in found.findings)
    assert {f.document_id for f in found.findings if f.kind == "stale_points"} == {delta}
    assert qdrant.count(collection, exact=True).count == point_count  # report-only

    repaired = reconciler.reconcile(repair=True)
    assert repaired.repaired_count == repaired.finding_count == sum(expected.values())
    clean = reconciler.reconcile()
    assert clean.clean, clean.findings
    remaining = points_by_document(services, collection)
    assert delta not in remaining
    chunk_total = scalar(
        engine,
        "SELECT count(*) FROM chunks c JOIN chunk_sets s USING (chunk_set_id) "
        "JOIN documents d ON d.document_id = s.document_id "
        "WHERE d.lifecycle_state = 'active' AND d.current_version_id = s.version_id",
    )
    assert qdrant.count(collection, exact=True).count == chunk_total
    assert [r.run_id for r in reconciler.reports()][:3] == [
        clean.run_id,
        repaired.run_id,
        found.run_id,
    ]
    abandoned = RunHistory(engine).failures(stage="chunking")
    assert [f.error_type for f in abandoned] == ["AbandonedRun"]
    assert scalar(engine, "SELECT count(*) FROM pipeline_runs WHERE status = 'running'") == 1

    # Repaired stores serve retrieval again; the deleted document is unreachable.
    retrieval = RetrievalService(engine, qdrant, services.indexing.settings)
    for method in ("bm25", "vector"):
        result = retrieval.retrieve(
            RetrievalRequest(query="reconciliation derived stores", method=method), record=False
        )
        assert result.hits and delta not in {hit.document_id for hit in result.hits}

    # Bronze without a readable source cannot be restored, so the CLI exits 1.
    files["alpha.md"].unlink()
    remove_object(
        services,
        scalar(engine, "SELECT storage_uri FROM document_versions WHERE document_id = :d", d=alpha),
    )
    stuck = cli.invoke(app, ["reconcile", "--repair", "--check", "objects"])
    assert stuck.exit_code == 1, stuck.output
    assert '"repairable":false' in stuck.output and "no readable source" in stuck.output
    refused = cli.invoke(app, ["reconcile", "--check", "magic"])
    assert refused.exit_code == 2


def test_reconciliation_rebuilds_a_dropped_collection_and_purges_old_versions(
    files: dict[str, Path], services: Services, reconciler: Reconciler, cli: CliRunner
) -> None:
    build_files(services, [files["alpha.md"], files["beta.md"]])
    qdrant, collection = services.indexing.client, collection_of(services)
    count = qdrant.count(collection, exact=True).count
    qdrant.delete_collection(collection)

    found = cli.invoke(app, ["reconcile", "--check", "vectors"])
    assert found.exit_code == 1 and found.output.count('"kind":"missing_collection"') == 2
    fixed = cli.invoke(app, ["reconcile", "--repair", "--check", "vectors"])
    assert fixed.exit_code == 0, fixed.output
    assert qdrant.count(collection, exact=True).count == count

    # A new version supersedes the old one; the old version's points become stale.
    original = files["alpha.md"].read_text()
    files["alpha.md"].write_text(original + "\nA second paragraph makes a second version.\n")
    [rebuilt] = build_files(services, [files["alpha.md"]])
    assert rebuilt.stages["indexing"] == "created"
    [stale] = reconciler.reconcile(checks=["vectors"]).findings
    assert stale.kind == "stale_points"
    assert reconciler.reconcile(repair=True, checks=["vectors"]).repaired_count == 1

    # Purging forgot the old version as indexed, so making it current re-indexes it.
    files["alpha.md"].write_text(original)
    [reverted] = build_files(services, [files["alpha.md"]])
    assert reverted.stages["indexing"] == "created"
    assert [f.kind for f in reconciler.reconcile(checks=["vectors"]).findings] == ["stale_points"]


# History API and CLI --------------------------------------------------------------------


def test_run_history_and_reconciliation_endpoints(
    files: dict[str, Path], services: Services, cli: CliRunner
) -> None:
    document = services.ingestion.ingest_file(files["gamma.md"]).document_id
    pipeline = DocumentPipeline(services)
    with (
        patch.object(services.indexing.client, "upsert", side_effect=ValueError("x")),
        pytest.raises(ValueError),
    ):
        pipeline.run(document, STAGES[1:])
    client = TestClient(create_app(*_app_services(services)))
    with client:
        failures = client.get("/pipeline/failures")
        by_stage = client.get("/pipeline/failures", params={"stage": "chunking"})
        [failure] = failures.json()
        run = client.get(f"/pipeline/runs/{failure['latest_run_id']}")
        listed = client.get("/pipeline/runs", params={"document_id": str(document)})
        failed_runs = client.get("/pipeline/runs", params={"status": "failed"})
        unknown = client.get(f"/pipeline/runs/{uuid4()}")
        too_many = client.get("/pipeline/runs", params={"limit": 501})
        report = client.post("/reconciliation", json={"checks": ["runs", "lexical"]})
        bad_check = client.post("/reconciliation", json={"checks": ["magic"]})
        reports = client.get("/reconciliation/reports")
        one = client.get(f"/reconciliation/reports/{report.json()['run_id']}")
        no_report = client.get(f"/reconciliation/reports/{uuid4()}")
    assert failures.status_code == 200 and by_stage.json() == []
    assert failure["stage"] == "indexing" and failure["attempt_count"] == 1
    assert {"first_failed_at", "last_failed_at", "error_type", "error_message"} <= set(failure)
    assert run.json()["attempts"][0]["status"] == "failed"
    assert [r["stage"] for r in listed.json()] == ["indexing", *reversed(STAGES[:-1])]
    assert [r["stage"] for r in failed_runs.json()] == ["indexing"]
    assert (unknown.status_code, too_many.status_code, bad_check.status_code) == (404, 422, 422)
    assert report.status_code == 200 and report.json()["finding_count"] == 0
    assert [r["run_id"] for r in reports.json()] == [report.json()["run_id"]]
    assert one.json() == report.json() and no_report.status_code == 404

    runs = cli.invoke(app, ["runs", "--document", str(document), "--limit", "2"])
    assert runs.exit_code == 0 and runs.output.count("\n") == 2
    listed_failures = cli.invoke(app, ["failures"])
    assert listed_failures.exit_code == 0 and '"stage":"indexing"' in listed_failures.output


def _app_services(services: Services) -> tuple[Any, ...]:
    retrieval = RetrievalService(
        services.engine, services.indexing.client, services.indexing.settings
    )
    return (
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )
