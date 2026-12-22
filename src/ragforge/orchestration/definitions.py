"""Dagster assets, jobs, sensors, and schedules over the Dagster-free pipeline.

Load with ``dagster dev -m ragforge.orchestration.definitions`` (needs the
``orchestration`` extra). Assets are partitioned by document ID; each one runs a
single stage through `DocumentPipeline`, whose checkpoints make every
materialization idempotent and every resume skip finished work.

Failure handling has two layers. A stage retries transient storage errors itself
and records every attempt; if it still fails transiently, the step's Dagster
retry policy runs it again later. Permanent errors raise `Failure` with retries
disabled. A quarantine or a skipped stage yields no materialization, so Dagster
skips the downstream assets instead of failing them.

Correlation and tracing. A run's correlation ID is its ``ragforge/correlation_id`` tag
when that is a UUID, else its Dagster run ID. Every step opens a ``dagster.step`` span
inside that correlation, so the step's stage runs, logs, and spans share the trace of
the API request or CLI command that tagged the run, and flushes its spans before it
returns because steps may run in short-lived processes. The document sensor tags the run
it requests for a document with the correlation of the ingestion run that made the
change, so a document uploaded with ``X-Correlation-ID: X`` is processed under X.

Lakehouse. With the ``lakehouse`` extra installed there is also a `lakehouse_export` asset,
a validation job, and a maintenance job. The export follows the evaluation in its job, so
the corpus an evaluation measured is exported and pinned before it can change.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import dagster as dg
import orjson
from sqlalchemy import text

from ragforge.config import Settings, get_settings
from ragforge.domain.errors import ConflictError
from ragforge.evaluation.chunking import corpus_files
from ragforge.evaluation.retrieval import STANDARD_CONFIGURATIONS, RetrievalEvaluator, load_dataset
from ragforge.observability import configure_logging
from ragforge.observability.tracing import (
    CORRELATION_TAG,
    configure_tracing,
    correlation_scope,
    flush_tracing,
    span,
)
from ragforge.orchestration.model_migration import ModelMigrations
from ragforge.orchestration.pipeline import (
    STAGES,
    DocumentPipeline,
    Services,
    Stage,
    StageReport,
)
from ragforge.orchestration.reconciliation import CHECKS, Check, Reconciler
from ragforge.processing.stage import is_transient, persistable_message
from ragforge.retrieval.service import RetrievalService

if TYPE_CHECKING:
    from ragforge.lakehouse.store import Lakehouse

DOCUMENTS = dg.DynamicPartitionsDefinition(name="documents")
DAYS = dg.DailyPartitionsDefinition(start_date="2024-01-01", timezone="UTC")
RESOURCE = "ragforge"
ASSET_STAGES: dict[str, Stage] = {
    "bronze_document": "ingestion",
    "silver_document": "normalization",
    "gold_chunk_set": "chunking",
    "lexical_index": "lexical_indexing",
    "embedding_set": "embedding",
    "vector_index": "indexing",
}
STAGE_ASSETS = {stage: asset for asset, stage in ASSET_STAGES.items()}
ASSET_DEPS: dict[str, list[str]] = {
    "bronze_document": [],
    "silver_document": ["bronze_document"],
    "gold_chunk_set": ["silver_document"],
    "lexical_index": ["gold_chunk_set"],
    "embedding_set": ["gold_chunk_set"],
    "vector_index": ["embedding_set"],
}
DESCRIPTIONS = {
    "bronze_document": "Current Bronze version; re-reads a filesystem source when readable.",
    "silver_document": "Normalized Silver artifact of the current version.",
    "gold_chunk_set": "Chunk set under the default chunking configuration.",
    "lexical_index": "BM25 postings for the chunk set.",
    "embedding_set": "Vectors for the chunk set under the configured model.",
    "vector_index": "Qdrant points of the embedding set.",
}
SENSOR_BATCH = 500
LAKEHOUSE_INSTALLED = find_spec("pyiceberg") is not None


@dataclass
class Platform:
    """The resource every asset, op, and sensor uses."""

    services: Services
    settings: Settings
    model: str | None = None
    pipeline: DocumentPipeline = field(init=False)
    reconciler: Reconciler = field(init=False)

    def __post_init__(self) -> None:
        self.pipeline = DocumentPipeline(self.services, self.model)
        self.reconciler = Reconciler(self.services, self.settings)

    @cached_property
    def retrieval(self) -> RetrievalService:
        return RetrievalService(self.services.engine, self.services.indexing.client, self.settings)

    @cached_property
    def migrations(self) -> ModelMigrations:
        return ModelMigrations(self.services, self.retrieval)

    @cached_property
    def lakehouse(self) -> "Lakehouse":
        from ragforge.lakehouse.store import Lakehouse

        return Lakehouse(self.services.engine, self.services.ingestion.objects, self.settings)

    def ingestion_correlation(self, document: UUID, changed_at: datetime) -> UUID | None:
        """Correlation of the ingestion run that changed `document` at `changed_at`.

        Ingestion sets ``documents.updated_at`` and closes its run in one transaction, so
        the run's ``finished_at`` equals the change's ``updated_at``. The query takes the
        latest succeeded ingestion run finishing at or before `changed_at`: that run, or
        when none matches exactly (a later transaction touched the row) the nearest earlier
        one. None when the document has no succeeded ingestion run.
        """

        with self.services.engine.connect() as connection:
            found: UUID | None = connection.scalar(
                text(
                    "SELECT correlation_id FROM pipeline_runs WHERE stage = 'ingestion' "
                    "AND status = 'succeeded' AND document_id = :document "
                    "AND finished_at <= :changed_at ORDER BY finished_at DESC LIMIT 1"
                ),
                {"document": document, "changed_at": changed_at},
            )
            return found

    def close(self) -> None:
        self.services.close()


@dg.resource(
    config_schema={
        "model": dg.Field(
            dg.Noneable(str), default_value=None, description="Embedding model selector"
        )
    },
    description="RAGForge services built from RAGFORGE_* settings.",
)
def ragforge_resource(context: dg.InitResourceContext) -> Iterator[Platform]:
    settings = get_settings()
    configure_logging(settings.log_level)
    configure_tracing(settings)
    platform = Platform(
        Services.from_settings(settings), settings, (context.resource_config or {}).get("model")
    )
    try:
        yield platform
    finally:
        platform.close()


def _platform(context: Any) -> Platform:
    return cast(Platform, getattr(context.resources, RESOURCE))


def run_correlation(run: Any) -> UUID:
    """The run's `ragforge/correlation_id` tag when it is a UUID, else its run ID."""

    tag = (run.tags or {}).get(CORRELATION_TAG)
    if tag:
        try:
            return UUID(str(tag))
        except ValueError:
            pass
    return UUID(run.run_id)


@contextmanager
def step_scope(context: Any, attributes: dict[str, str | None]) -> Iterator[UUID]:
    """Run a step body inside its run's correlation and a `dagster.step` span.

    Spans are flushed on the way out: a step may run in a process that exits right after.
    """

    correlation = run_correlation(context.run)
    named: dict[str, str] = {"dagster.run_id": context.run.run_id}
    named.update({key: value for key, value in attributes.items() if value is not None})
    try:
        with correlation_scope(correlation), span("dagster.step", named):
            yield correlation
    finally:
        flush_tracing()


def _partition(context: Any) -> str | None:
    return str(context.partition_key) if context.has_partition_key else None


def retry_policy(settings: Settings) -> dg.RetryPolicy:
    return dg.RetryPolicy(
        max_retries=settings.orchestration_max_retries,
        delay=settings.orchestration_retry_delay_seconds,
        backoff=dg.Backoff.EXPONENTIAL,
        jitter=dg.Jitter.PLUS_MINUS,
    )


def stage_failure(stage: str, document: str, error: Exception) -> dg.Failure:
    """A permanent stage error, which no Dagster retry could change."""

    return dg.Failure(
        description=f"{persistable_message(stage, error)} Document {document}.",
        metadata={"stage": stage, "document_id": document, "error_type": type(error).__name__},
        allow_retries=False,
    )


def report_metadata(report: StageReport) -> dict[str, Any]:
    metadata: dict[str, Any] = {"stage": report.stage, "status": report.status}
    for key in ("input_id", "output_id", "quarantine_id", "run_id", "reason"):
        if (value := getattr(report, key)) is not None:
            metadata[key] = str(value)
    metadata["attempts"] = report.attempts
    return metadata


def run_document_stage(
    platform: Platform, stage: Stage, partition: str, correlation: str
) -> StageReport:
    """Run one stage, leaving transient errors to the step's retry policy."""

    try:
        return platform.pipeline.run_stage(stage, UUID(partition), UUID(correlation))
    except Exception as error:
        if is_transient(error):
            raise
        raise stage_failure(stage, partition, error) from error


def _stage_asset(name: str, policy: dg.RetryPolicy | None) -> dg.AssetsDefinition:
    stage = ASSET_STAGES[name]

    @dg.asset(
        name=name,
        partitions_def=DOCUMENTS,
        deps=ASSET_DEPS[name],
        group_name="documents",
        description=DESCRIPTIONS[name],
        output_required=False,
        retry_policy=policy,
        required_resource_keys={RESOURCE},
    )
    def stage_asset(context: dg.AssetExecutionContext) -> Iterator[dg.MaterializeResult[None]]:
        attributes = {"dagster.asset": name, "dagster.partition": _partition(context)}
        with step_scope(context, attributes) as correlation:
            report = run_document_stage(
                _platform(context), stage, context.partition_key, str(correlation)
            )
        if report.proceeds:
            yield dg.MaterializeResult(metadata=report_metadata(report))
            return
        # Quarantined or skipped: no materialization, so downstream assets are skipped.
        context.log_event(
            dg.AssetObservation(
                asset_key=context.asset_key,
                partition=context.partition_key,
                metadata=report_metadata(report),
            )
        )
        context.log.warning(f"{stage} {report.status}: {report.reason or report.quarantine_id}")

    return stage_asset


def document_assets(policy: dg.RetryPolicy | None) -> list[dg.AssetsDefinition]:
    return [_stage_asset(name, policy) for name in ASSET_STAGES]


@dg.asset(
    name="retrieval_evaluation",
    deps=["lexical_index", "vector_index"],
    group_name="evaluation",
    description="Retrieval metrics on RAGFORGE_EVALUATION_DATASET over the current corpus.",
    output_required=False,
    required_resource_keys={RESOURCE},
)
def retrieval_evaluation(context: dg.AssetExecutionContext) -> Iterator[dg.MaterializeResult[None]]:
    platform = _platform(context)
    dataset = platform.settings.evaluation_dataset
    if dataset is None:
        context.log.info("RAGFORGE_EVALUATION_DATASET is not set; nothing to evaluate")
        return
    with step_scope(context, {"dagster.asset": "retrieval_evaluation"}):
        loaded = load_dataset(dataset, platform.settings.evaluation_root or dataset.parent)
        templates = [
            template.model_copy(
                update={"model": platform.model if template.method != "bm25" else None}
            )
            for template in STANDARD_CONFIGURATIONS
        ]
        reports = RetrievalEvaluator(platform.retrieval).evaluate(loaded, templates, k=10)
    metadata: dict[str, Any] = {
        "dataset_sha256": loaded.sha256,
        "corpus_sha256": reports[0].corpus_sha256,
        "queries": reports[0].queries,
    }
    for report in reports:
        for metric, value in report.metrics.items():
            metadata[f"{report.label}/{metric}"] = value
    yield dg.MaterializeResult(metadata=metadata)


def lakehouse_failure(stage: str, error: Exception) -> Exception:
    """Transient errors as they are, for the retry policy; others as a final failure."""

    if is_transient(error):
        return error
    return dg.Failure(
        description=persistable_message(stage, error),
        metadata={"stage": stage, "error_type": type(error).__name__},
        allow_retries=False,
    )


def lakehouse_assets(policy: dg.RetryPolicy | None) -> list[dg.AssetsDefinition]:
    """The export asset, or nothing without the `lakehouse` extra."""

    if not LAKEHOUSE_INSTALLED:
        return []

    @dg.asset(
        name="lakehouse_export",
        deps=["retrieval_evaluation"],
        group_name="lakehouse",
        description="Iceberg tables brought up to date with PostgreSQL, and new evaluations "
        "pinned to the snapshots that reproduce their corpus.",
        retry_policy=policy,
        required_resource_keys={RESOURCE},
    )
    def lakehouse_export(context: dg.AssetExecutionContext) -> dg.MaterializeResult[None]:
        from ragforge.lakehouse.corpora import EvaluationCorpora
        from ragforge.lakehouse.sync import LakehouseSync

        lakehouse = _platform(context).lakehouse
        with step_scope(context, {"dagster.asset": "lakehouse_export"}) as correlation:
            try:
                report = LakehouseSync(lakehouse).sync(correlation)
                pins = EvaluationCorpora(lakehouse).pin_pending()
            except Exception as error:
                raise lakehouse_failure("lakehouse_sync", error) from error
        metadata: dict[str, Any] = {
            "run_id": str(report.run_id),
            "outcome": report.outcome,
            "commits": report.commits,
            "evaluations_pinned": sum(pin.status == "pinned" for pin in pins),
            "evaluations_diverged": sum(pin.status == "diverged" for pin in pins),
        }
        metadata.update({f"exported/{name}": count for name, count in report.exported.items()})
        return dg.MaterializeResult(metadata=metadata)

    return [lakehouse_export]


@dg.op(required_resource_keys={RESOURCE})
def validate_lakehouse(context: dg.OpExecutionContext) -> None:
    """Build the dbt models over the latest complete commit and run every data test."""

    from ragforge.lakehouse.validation import LakehouseValidator

    with step_scope(context, {"dagster.op": "validate_lakehouse"}) as correlation:
        try:
            report = LakehouseValidator(_platform(context).lakehouse).validate(
                correlation_id=correlation
            )
        except Exception as error:
            raise lakehouse_failure("lakehouse_validation", error) from error
    context.log.info(
        f"commit {report.commit_id}: {report.models} models built, {report.checks} checks passed"
    )


@dg.op(
    required_resource_keys={RESOURCE},
    config_schema={"dry_run": dg.Field(bool, default_value=False)},
)
def maintain_lakehouse(context: dg.OpExecutionContext) -> None:
    """Compact small files, expire old snapshots, and delete unreferenced files."""

    from ragforge.lakehouse.maintenance import LakehouseMaintenance

    with step_scope(context, {"dagster.op": "maintain_lakehouse"}) as correlation:
        try:
            report = LakehouseMaintenance(_platform(context).lakehouse).maintain(
                context.op_config["dry_run"], correlation
            )
        except Exception as error:
            raise lakehouse_failure("lakehouse_maintenance", error) from error
    context.log.info(
        f"{len(report.compacted)} partitions compacted, {len(report.expired_commits)} commits "
        f"expired, {report.deleted_files} files ({report.deleted_bytes} bytes) deleted"
    )


@dg.op(
    required_resource_keys={RESOURCE},
    config_schema={
        "refresh_sources": dg.Field(
            bool, default_value=False, description="Re-read filesystem sources first"
        )
    },
)
def process_day(context: dg.OpExecutionContext) -> None:
    """Run every stage for documents whose current version was ingested that UTC day."""

    platform = _platform(context)
    window = context.partition_time_window
    failed: list[tuple[str, Exception]] = []
    with step_scope(
        context, {"dagster.op": "process_day", "dagster.partition": _partition(context)}
    ) as correlation:
        documents = platform.pipeline.documents_created_between(window.start, window.end)
        keys = [str(document) for document in documents]
        if missing := [
            k for k in keys if not context.instance.has_dynamic_partition("documents", k)
        ]:
            context.instance.add_dynamic_partitions("documents", missing)
        stages = STAGES if context.op_config["refresh_sources"] else STAGES[1:]
        for document in documents:
            try:
                reports = platform.pipeline.run(document, stages, correlation)
            except Exception as error:
                failed.append((str(document), error))
                context.log.error(f"document {document} failed: {type(error).__name__}")
                continue
            for report in reports:
                if report.status == "created":
                    context.log_event(
                        dg.AssetMaterialization(
                            asset_key=STAGE_ASSETS[report.stage],
                            partition=str(document),
                            metadata=report_metadata(report),
                        )
                    )
    context.log.info(f"{context.partition_key}: {len(documents) - len(failed)} documents ok")
    if failed:
        raise dg.Failure(
            description=f"{len(failed)} of {len(documents)} documents failed",
            metadata={
                "failed_documents": [document for document, _ in failed],
                "error_types": sorted({type(error).__name__ for _, error in failed}),
            },
            # Finished documents are checkpointed, so a retry redoes only the failures.
            allow_retries=all(is_transient(error) for _, error in failed),
        )


@dg.op(
    required_resource_keys={RESOURCE},
    config_schema={
        "repair": dg.Field(bool, default_value=False),
        "checks": dg.Field([str], default_value=list(CHECKS)),
        "abandoned_after_seconds": dg.Field(dg.Noneable(int), default_value=None),
        "garbage_retention_seconds": dg.Field(dg.Noneable(int), default_value=None),
    },
)
def reconcile(context: dg.OpExecutionContext) -> None:
    """Compare metadata with objects, postings, and vectors, and find garbage; optionally
    repair and collect."""

    config = context.op_config
    unknown = set(config["checks"]) - set(CHECKS)
    if unknown:
        raise dg.Failure(f"unknown checks: {', '.join(sorted(unknown))}", allow_retries=False)
    with step_scope(context, {"dagster.op": "reconcile"}) as correlation:
        report = _platform(context).reconciler.reconcile(
            repair=config["repair"],
            checks=cast(list[Check], config["checks"]),
            abandoned_after_seconds=config["abandoned_after_seconds"],
            garbage_retention_seconds=config["garbage_retention_seconds"],
            correlation_id=correlation,
        )
    kinds = sorted({finding.kind for finding in report.findings})
    context.log.info(
        f"reconciliation run {report.run_id}: {report.finding_count} findings "
        f"({', '.join(kinds) or 'none'}), {report.repaired_count} repaired"
    )


@dg.op(
    required_resource_keys={RESOURCE},
    config_schema={
        "limit": dg.Field(
            dg.Noneable(int), default_value=None, description="Index at most this many documents"
        )
    },
)
def build_candidate(context: dg.OpExecutionContext) -> None:
    """Embed the corpus with the candidate of the open model migration, in its own index."""

    migrations = _platform(context).migrations
    with step_scope(context, {"dagster.op": "build_candidate"}) as correlation:
        try:
            report = migrations.build(
                migrations.open_migration(),
                limit=context.op_config["limit"],
                correlation_id=correlation,
            )
        except (ConflictError, ValueError) as error:
            raise dg.Failure(description=str(error), allow_retries=False) from error
    context.log.info(
        f"{report.model}: {report.built} documents indexed, {report.quarantined} quarantined, "
        f"{report.vectors_generated} vectors generated, {report.coverage.pending} pending"
    )
    if report.failures:
        raise dg.Failure(
            description=f"{len(report.failures)} documents failed",
            metadata={
                "failed_documents": [str(failure.document_id) for failure in report.failures],
                "error_types": sorted({failure.error_type for failure in report.failures}),
            },
        )


@dg.op(
    required_resource_keys={RESOURCE},
    config_schema={"paths": dg.Field([str], description="Files or directories to ingest")},
)
def ingest_paths(context: dg.OpExecutionContext) -> None:
    """Ingest local files; the document sensor then schedules their processing."""

    platform = _platform(context)
    with step_scope(context, {"dagster.op": "ingest_paths"}) as correlation:
        files = corpus_files(Path(path) for path in context.op_config["paths"])
        for file in files:
            result = platform.services.ingestion.ingest_file(file, correlation)
            context.log.info(f"{file.name}: {result.outcome} {result.document_id}")


def operation_jobs(policy: dg.RetryPolicy | None) -> list[dg.JobDefinition]:
    """The backfill, reconciliation, ingestion, and model migration jobs, which retry.

    Each op is idempotent: a retried backfill skips checkpointed documents, a
    retried reconciliation converges, re-ingesting unchanged files is a no-op, and a
    retried migration build continues with the documents its index still lacks.
    """

    @dg.job(
        name="date_backfill_job",
        partitions_def=DAYS,
        op_retry_policy=policy,
        description="Process documents ingested on a UTC day.",
    )
    def date_backfill_job() -> None:
        process_day()

    @dg.job(
        name="reconciliation_job",
        op_retry_policy=policy,
        description="Find and optionally repair metadata, object, and index divergence, "
        "and collect vectors and postings no current version uses.",
    )
    def reconciliation_job() -> None:
        reconcile()

    @dg.job(
        name="ingestion_job",
        op_retry_policy=policy,
        description="Ingest local files or directories.",
    )
    def ingestion_job() -> None:
        ingest_paths()

    @dg.job(
        name="model_migration_build_job",
        op_retry_policy=policy,
        description="Re-embed the corpus with the candidate of the open model migration. "
        "Evaluation and promotion stay decisions of an operator.",
    )
    def model_migration_build_job() -> None:
        build_candidate()

    return [date_backfill_job, reconciliation_job, ingestion_job, model_migration_build_job]


def lakehouse_jobs(policy: dg.RetryPolicy | None) -> list[dg.JobDefinition]:
    """The validation and maintenance jobs, or nothing without the `lakehouse` extra."""

    if not LAKEHOUSE_INSTALLED:
        return []

    @dg.job(
        name="lakehouse_validation_job",
        op_retry_policy=policy,
        description="dbt models and data tests over the latest lakehouse commit, in DuckDB.",
    )
    def lakehouse_validation_job() -> None:
        validate_lakehouse()

    @dg.job(
        name="lakehouse_maintenance_job",
        op_retry_policy=policy,
        description="Compaction, snapshot retention, and removal of unreferenced files.",
    )
    def lakehouse_maintenance_job() -> None:
        maintain_lakehouse()

    return [lakehouse_validation_job, lakehouse_maintenance_job]


document_job = dg.define_asset_job(
    "document_pipeline",
    selection=dg.AssetSelection.groups("documents"),
    description="Every stage of one document partition, re-reading its source when readable.",
)
processing_job = dg.define_asset_job(
    "document_processing",
    selection=dg.AssetSelection.groups("documents") - dg.AssetSelection.assets("bronze_document"),
    description="Every stage after ingestion for one document partition.",
)
evaluation_job = dg.define_asset_job(
    "retrieval_evaluation_job",
    selection=dg.AssetSelection.assets(
        "retrieval_evaluation", *(["lakehouse_export"] if LAKEHOUSE_INSTALLED else [])
    ),
    description="Evaluate retrieval, then export and pin the corpus it measured.",
)
lakehouse_export_job = dg.define_asset_job(
    "lakehouse_export_job",
    selection=dg.AssetSelection.assets("lakehouse_export"),
    description="Bring the Iceberg tables up to date with PostgreSQL.",
)


@dataclass
class SensorCursor:
    """The `updated_at` watermark plus change keys already handled inside the overlap."""

    after: datetime | None = None
    seen: list[str] = field(default_factory=list)

    @classmethod
    def parse(cls, value: str | None) -> "SensorCursor":
        if not value:
            return cls()
        data = orjson.loads(value)
        after = data.get("after")
        return cls(datetime.fromisoformat(after) if after else None, list(data.get("seen", [])))

    def dump(self) -> str:
        return orjson.dumps(
            {"after": self.after.isoformat() if self.after else None, "seen": self.seen}
        ).decode()


def change_key(document: UUID, version: UUID | None, updated_at: datetime) -> str:
    return f"{document}:{version}:{updated_at.astimezone(UTC).isoformat()}"


def document_changes(
    platform: Platform,
    cursor: SensorCursor,
    has_partition: Any,
    correlation_of: Callable[[UUID, datetime], UUID | None] | None = None,
) -> tuple[dg.SensorResult, SensorCursor]:
    """Turn documents changed since the cursor into partitions, runs, and Bronze events.

    With `correlation_of`, each run request is tagged `ragforge/correlation_id` with the
    correlation of the ingestion run behind the change (`Platform.ingestion_correlation`),
    so the run continues the trace of the request that ingested the document.

    The watermark is read back by `sensor_lookback_seconds` because `updated_at`
    is set when a transaction starts, so a slow transaction can commit a time
    earlier than one already seen. Keys inside that overlap are remembered so a
    change is handled once.
    """

    lookback = timedelta(seconds=platform.settings.sensor_lookback_seconds)
    since = cursor.after - lookback if cursor.after else None
    changes = platform.pipeline.changes(since, SENSOR_BATCH)
    seen = set(cursor.seen)
    new_partitions: list[str] = []
    runs: list[dg.RunRequest] = []
    events: list[dg.AssetMaterialization] = []
    for change in changes:
        key = change_key(change.document_id, change.current_version_id, change.updated_at)
        if key in seen:
            continue
        seen.add(key)
        if change.lifecycle_state != "active":
            continue
        partition = str(change.document_id)
        if not has_partition(partition) and partition not in new_partitions:
            new_partitions.append(partition)
        events.append(
            dg.AssetMaterialization(
                asset_key="bronze_document",
                partition=partition,
                metadata={"version_id": str(change.current_version_id), "source": "external"},
            )
        )
        correlation = (
            correlation_of(change.document_id, change.updated_at) if correlation_of else None
        )
        tags = {CORRELATION_TAG: str(correlation)} if correlation else None
        runs.append(dg.RunRequest(run_key=key, partition_key=partition, tags=tags))
    after = max([change.updated_at for change in changes], default=cursor.after)
    floor = after - lookback if after else None
    kept = [
        key for key in seen if floor is None or datetime.fromisoformat(key.split(":", 2)[2]) > floor
    ]
    next_cursor = SensorCursor(after, sorted(kept))
    result = dg.SensorResult(
        run_requests=runs,
        cursor=next_cursor.dump(),
        dynamic_partitions_requests=[DOCUMENTS.build_add_request(new_partitions)]
        if new_partitions
        else [],
        asset_events=events,
    )
    return result, next_cursor


@dg.sensor(
    job=processing_job,
    minimum_interval_seconds=60,
    description="Process documents ingested or re-ingested outside Dagster (API, CLI).",
)
def document_sensor(
    context: dg.SensorEvaluationContext, ragforge: dg.ResourceParam[Platform]
) -> dg.SensorResult:
    result, _ = document_changes(
        ragforge,
        SensorCursor.parse(context.cursor),
        lambda key: context.instance.has_dynamic_partition("documents", key),
        ragforge.ingestion_correlation,
    )
    return result


def schedules(
    backfill: dg.JobDefinition,
    reconciliation: dg.JobDefinition,
    lakehouse: Sequence[dg.JobDefinition] = (),
) -> list[dg.ScheduleDefinition]:
    """Daily backfill of the previous day, nightly repair and garbage collection, and weekly
    evaluation. With a lakehouse: an hourly export, nightly maintenance and validation."""

    daily = dg.build_schedule_from_partitioned_job(
        backfill, hour_of_day=1, name="daily_documents_schedule"
    )
    # Only asset jobs give an unresolved schedule; an op job's is resolved.
    assert isinstance(daily, dg.ScheduleDefinition)
    exporting = []
    if lakehouse:
        validation, maintenance = lakehouse
        exporting = [
            dg.ScheduleDefinition(name=name, job=job, cron_schedule=cron, execution_timezone="UTC")
            for name, job, cron in (
                ("lakehouse_export_schedule", lakehouse_export_job, "15 * * * *"),
                ("lakehouse_maintenance_schedule", maintenance, "30 3 * * *"),
                ("lakehouse_validation_schedule", validation, "0 5 * * *"),
            )
        ]
    return [
        daily,
        dg.ScheduleDefinition(
            name="reconciliation_schedule",
            job=reconciliation,
            cron_schedule="30 2 * * *",
            execution_timezone="UTC",
            run_config={"ops": {"reconcile": {"config": {"repair": True}}}},
        ),
        dg.ScheduleDefinition(
            name="evaluation_schedule",
            job=evaluation_job,
            cron_schedule="0 4 * * 1",
            execution_timezone="UTC",
        ),
        *exporting,
    ]


def build_definitions(
    settings: Settings | None = None,
    policy: dg.RetryPolicy | None = None,
    resources: dict[str, Any] | None = None,
    extra_assets: Sequence[dg.AssetsDefinition] = (),
) -> dg.Definitions:
    """Every definition; schedules and the sensor start stopped until enabled."""

    settings = settings or get_settings()
    policy = policy or retry_policy(settings)
    backfill, reconciliation, ingestion, migration = operation_jobs(policy)
    exports = lakehouse_assets(policy)
    lakehouse = lakehouse_jobs(policy)
    return dg.Definitions(
        assets=[*document_assets(policy), retrieval_evaluation, *exports, *extra_assets],
        jobs=[
            document_job,
            processing_job,
            evaluation_job,
            backfill,
            reconciliation,
            ingestion,
            migration,
            *([lakehouse_export_job] if exports else []),
            *lakehouse,
        ],
        sensors=[document_sensor],
        schedules=schedules(backfill, reconciliation, lakehouse),
        resources=resources or {RESOURCE: ragforge_resource},
    )


defs = build_definitions()
"""Loaded by ``dagster dev -m ragforge.orchestration.definitions``."""

__all__ = [
    "DOCUMENTS",
    "Platform",
    "build_definitions",
    "defs",
    "document_assets",
    "document_changes",
]
