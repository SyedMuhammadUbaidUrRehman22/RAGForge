"""M6 orchestration logic that needs no running services."""

import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from ragforge.config import Settings
from ragforge.domain.errors import ConflictError
from ragforge.ingestion.service import local_source
from ragforge.orchestration.model_migration import BuildFailure, BuildReport, CoverageSummary
from ragforge.orchestration.pipeline import (
    STAGES,
    DocumentChange,
    DocumentPipeline,
    Services,
    Stage,
    StageReport,
)
from ragforge.orchestration.reconciliation import ReconciliationReport
from ragforge.processing.stage import checkpoint_state

dg = pytest.importorskip("dagster")

from ragforge.orchestration import definitions  # noqa: E402


class ScriptedPipeline(DocumentPipeline):
    """Returns a scripted status per stage instead of calling services."""

    def __init__(self, statuses: dict[Stage, str]) -> None:
        super().__init__(cast(Services, None))
        self.statuses = statuses
        self.calls: list[Stage] = []

    def run_stage(
        self, stage: Stage, document: UUID, correlation_id: UUID | None = None
    ) -> StageReport:
        self.calls.append(stage)
        status = self.statuses.get(stage, "created")
        return StageReport(stage=stage, document_id=document, status=status)  # type: ignore[arg-type]


def test_pipeline_runs_in_dependency_order_and_stops_at_a_quarantine() -> None:
    pipeline = ScriptedPipeline({"chunking": "quarantined"})
    reports = pipeline.run(uuid4())
    assert pipeline.calls == ["ingestion", "normalization", "chunking"]
    assert [report.status for report in reports] == ["created", "created", "quarantined"]


def test_a_blocked_branch_does_not_stop_its_sibling() -> None:
    pipeline = ScriptedPipeline({"lexical_indexing": "skipped", "embedding": "quarantined"})
    pipeline.run(uuid4())
    assert pipeline.calls == list(STAGES[:-1])  # indexing waits on the quarantined embedding

    pipeline = ScriptedPipeline({})
    pipeline.run(uuid4(), stages=["indexing", "normalization"])
    assert pipeline.calls == ["normalization", "indexing"]


def test_checkpoint_states_follow_prior_outcomes() -> None:
    assert checkpoint_state(None) == "pending"
    assert checkpoint_state("unchanged") == "done"
    assert checkpoint_state("created") == "done"
    assert checkpoint_state("quarantined") == "quarantined"


def test_local_source_reads_only_local_file_uris(tmp_path: Path) -> None:
    file = tmp_path / "a b.md"
    file.write_text("x")
    assert local_source(file.resolve().as_uri()) == file.resolve()
    assert local_source("upload://local/a.md") is None
    assert local_source("file://server/share/a.md") is None


def test_definitions_load_with_every_job_schedule_and_sensor() -> None:
    defs = definitions.defs
    assert {job.name for job in defs.resolve_all_job_defs()} >= {
        "document_pipeline",
        "document_processing",
        "date_backfill_job",
        "reconciliation_job",
        "ingestion_job",
        "retrieval_evaluation_job",
    }
    assets = {key.to_user_string() for key in defs.resolve_asset_graph().get_all_asset_keys()}
    lakehouse = {"lakehouse_export"} if definitions.LAKEHOUSE_INSTALLED else set()
    assert assets == {*definitions.ASSET_STAGES, "retrieval_evaluation", *lakehouse}
    assert defs.resolve_sensor_def("document_sensor") is not None
    names = ["daily_documents_schedule", "reconciliation_schedule", "evaluation_schedule"]
    if definitions.LAKEHOUSE_INSTALLED:
        names += [
            "lakehouse_export_schedule",
            "lakehouse_maintenance_schedule",
            "lakehouse_validation_schedule",
        ]
    for name in names:
        schedule = defs.resolve_schedule_def(name)
        assert schedule.default_status == dg.DefaultScheduleStatus.STOPPED
    assert set(definitions.ASSET_STAGES.values()) == set(STAGES)


def test_an_evaluation_exports_its_corpus_in_the_same_job() -> None:
    pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")
    job = definitions.defs.resolve_job_def("retrieval_evaluation_job")
    graph = definitions.defs.resolve_asset_graph()
    assert {node.name for node in job.nodes} == {"retrieval_evaluation", "lakehouse_export"}
    assert graph.get(dg.AssetKey("lakehouse_export")).parent_keys == {
        dg.AssetKey("retrieval_evaluation")
    }


def test_definitions_load_without_the_lakehouse_extra() -> None:
    """In a fresh process, because the definitions decide while they are imported."""

    code = (
        "import sys\n"
        "sys.modules.update(pyiceberg=None, pyarrow=None, duckdb=None, dbt=None)\n"
        "import importlib.util as u\n"
        "find = u.find_spec\n"
        "u.find_spec = lambda name, *a: None if name == 'pyiceberg' else find(name, *a)\n"
        "from ragforge.orchestration.definitions import defs\n"
        "names = {job.name for job in defs.resolve_all_job_defs()}\n"
        "assert not any('lakehouse' in name for name in names), names\n"
        "assert [n.name for n in defs.resolve_job_def('retrieval_evaluation_job').nodes] == "
        "['retrieval_evaluation']\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def test_retry_policy_comes_from_settings() -> None:
    policy = definitions.retry_policy(
        Settings(_env_file=None, orchestration_max_retries=4, orchestration_retry_delay_seconds=2)
    )
    assert (policy.max_retries, policy.delay, policy.backoff) == (4, 2, dg.Backoff.EXPONENTIAL)


@dataclass
class _Raising:
    error: Exception

    def run_stage(self, *args: Any) -> StageReport:
        raise self.error


def test_transient_errors_are_retried_by_dagster_and_permanent_ones_are_not() -> None:
    document, run = str(uuid4()), str(uuid4())

    def platform(error: Exception) -> Any:
        return SimpleNamespace(pipeline=_Raising(error))

    with pytest.raises(ConnectionError):
        definitions.run_document_stage(platform(ConnectionError("down")), "chunking", document, run)
    with pytest.raises(dg.Failure) as failure:
        definitions.run_document_stage(platform(ValueError("bad")), "chunking", document, run)
    assert failure.value.allow_retries is False
    assert "postgresql" not in (failure.value.description or "")
    with pytest.raises(dg.Failure):
        definitions.run_document_stage(platform(ConnectionError()), "chunking", "not-a-uuid", run)


class _FlakyReconciler:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def reconcile(self, **arguments: Any) -> ReconciliationReport:
        self.calls.append(arguments)
        if len(self.calls) == 1:
            raise ConnectionError("blip")
        return ReconciliationReport(
            run_id=uuid4(),
            correlation_id=arguments["correlation_id"],
            repair=arguments["repair"],
            finding_count=0,
            repaired_count=0,
            findings=[],
            created_at=datetime.now(UTC),
        )


def test_operation_jobs_retry_transient_failures_but_not_bad_config() -> None:
    _, reconciliation, _, _ = definitions.operation_jobs(dg.RetryPolicy(max_retries=1))
    flaky = _FlakyReconciler()
    resources = {definitions.RESOURCE: SimpleNamespace(reconciler=flaky)}

    result = reconciliation.execute_in_process(
        resources=resources, instance=dg.DagsterInstance.ephemeral()
    )
    assert result.success and len(flaky.calls) == 2
    assert flaky.calls[1]["correlation_id"] == UUID(result.run_id)
    assert flaky.calls[1]["checks"][-1] == "garbage"
    assert flaky.calls[1]["garbage_retention_seconds"] is None

    collected = reconciliation.execute_in_process(
        run_config={"ops": {"reconcile": {"config": {"garbage_retention_seconds": 0}}}},
        resources=resources,
        instance=dg.DagsterInstance.ephemeral(),
    )
    assert collected.success and flaky.calls[2]["garbage_retention_seconds"] == 0

    refused = reconciliation.execute_in_process(
        run_config={"ops": {"reconcile": {"config": {"checks": ["magic"]}}}},
        resources=resources,
        instance=dg.DagsterInstance.ephemeral(),
        raise_on_error=False,
    )
    assert not refused.success and len(flaky.calls) == 3


class _Migrations:
    """An open migration whose first build fails for one document."""

    def __init__(self, is_open: bool = True) -> None:
        self.is_open = is_open
        self.calls: list[dict[str, Any]] = []

    def open_migration(self) -> UUID:
        if not self.is_open:
            raise ConflictError("no model migration is open; start one first")
        return UUID(int=1)

    def build(self, migration: UUID, **arguments: Any) -> BuildReport:
        self.calls.append({"migration": migration, **arguments})
        failed = len(self.calls) == 1
        failure = BuildFailure(document_id=uuid4(), chunk_set_id=uuid4(), error_type="Timeout")
        return BuildReport(
            model="new@1",
            built=1,
            failures=[failure] if failed else [],
            coverage=CoverageSummary(
                model="new@1", chunk_sets=2, indexed=1, quarantined=0, pending=int(failed)
            ),
        )


def test_the_migration_job_builds_the_open_migration_and_retries_failed_documents() -> None:
    *_, job = definitions.operation_jobs(dg.RetryPolicy(max_retries=1))
    migrations = _Migrations()
    result = job.execute_in_process(
        run_config={"ops": {"build_candidate": {"config": {"limit": 5}}}},
        resources={definitions.RESOURCE: SimpleNamespace(migrations=migrations)},
        instance=dg.DagsterInstance.ephemeral(),
    )
    assert result.success and len(migrations.calls) == 2
    assert migrations.calls[1] == {
        "migration": UUID(int=1),
        "limit": 5,
        "correlation_id": UUID(result.run_id),
    }

    nothing_open = _Migrations(is_open=False)
    refused = job.execute_in_process(
        resources={definitions.RESOURCE: SimpleNamespace(migrations=nothing_open)},
        instance=dg.DagsterInstance.ephemeral(),
        raise_on_error=False,
    )
    assert not refused.success and nothing_open.calls == []


@dataclass
class _Changes:
    feed: list[DocumentChange]
    since: list[datetime | None] = field(default_factory=list)

    def changes(self, since: datetime | None, limit: int) -> list[DocumentChange]:
        self.since.append(since)
        return [change for change in self.feed if since is None or change.updated_at > since]


def test_document_sensor_handles_each_change_once_across_its_overlap() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    active, deleted = uuid4(), uuid4()
    feed = [
        DocumentChange(
            document_id=active, current_version_id=uuid4(), lifecycle_state="active", updated_at=now
        ),
        DocumentChange(
            document_id=deleted,
            current_version_id=uuid4(),
            lifecycle_state="deleted",
            updated_at=now + timedelta(seconds=1),
        ),
    ]
    source = _Changes(feed)
    platform = cast(
        definitions.Platform,
        SimpleNamespace(pipeline=source, settings=Settings(_env_file=None)),
    )
    known: set[str] = set()

    result, cursor = definitions.document_changes(
        platform, definitions.SensorCursor.parse(None), known.__contains__
    )
    assert [request.partition_key for request in result.run_requests] == [str(active)]
    assert result.dynamic_partitions_requests[0].partition_keys == [str(active)]
    assert [event.partition for event in result.asset_events] == [str(active)]
    assert cursor.after == now + timedelta(seconds=1)

    # The next tick re-reads the overlap but emits nothing it has handled.
    known.add(str(active))
    again, cursor = definitions.document_changes(
        platform, definitions.SensorCursor.parse(cursor.dump()), known.__contains__
    )
    assert source.since[-1] == now + timedelta(seconds=1) - timedelta(seconds=300)
    assert not again.run_requests and not again.asset_events
    assert not again.dynamic_partitions_requests

    # Re-ingestion changes updated_at, which is a new change for the same partition.
    feed.append(feed[0].model_copy(update={"updated_at": now + timedelta(minutes=10)}))
    third, cursor = definitions.document_changes(
        platform, definitions.SensorCursor.parse(cursor.dump()), known.__contains__
    )
    assert [request.partition_key for request in third.run_requests] == [str(active)]
    assert not third.dynamic_partitions_requests
    # Keys older than the overlap are forgotten, so the cursor stays small.
    assert len(cursor.seen) == 1
