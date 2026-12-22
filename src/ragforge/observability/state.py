"""Operational state metrics derived from PostgreSQL at scrape time.

Pipeline work runs in the API, CLI processes, and Dagster step subprocesses, so
in-process counters die with the process that did the work. PostgreSQL is the
control plane (ADR-001): runs, attempts, quarantine records, documents, and
artifacts are written there by every process, so `StateCollector` reports
throughput, failures, retries, quarantine, backlog, stalled work, and storage
growth from it, whichever process did the work.

Counters
    Counts come from tables whose rows the application never deletes: runs,
    attempts, and quarantine records are inserted once and only change status
    (a run goes `running` -> `succeeded`/`failed`; reconciliation fails abandoned
    runs and their attempts). Quarantine records are never resolved or removed:
    remediation creates a new configuration's output and leaves the record. Their
    foreign keys cascade only from documents, normalizations, and chunk sets,
    which are never hard-deleted (documents are soft-deleted). A counter can
    therefore only reset if an operator deletes rows by hand, which Prometheus
    treats as an ordinary counter reset.

Backlog (`ragforge_backlog_documents{stage}`)
    Queue depth of the batch path: active documents whose current version is ready
    for a stage (its upstream output exists) but has no finished output for it
    (done or quarantined) under the default configurations. Documents blocked by an
    unfinished or quarantined upstream stage are counted only by that upstream
    stage, so a quarantined document does not stay in every later queue. Covered
    stages and what "finished" means:

    - normalization: `normalized_documents` or a normalization quarantine, under the
      default parser's fingerprint for the version's MIME type.
    - chunking: `chunk_sets` or a chunking quarantine under the default chunking
      fingerprint, for documents whose normalization is done.
    - lexical_indexing: `lexical_index_sets` under the default analyzer, for
      documents with a chunk set.
    - embedding: `embedding_sets` or an embedding quarantine under the serving
      embedding model's fingerprint, for documents with a chunk set. That is the model of
      the latest promotion or rollback, or `settings.default_embedding_model` before the
      first. A pipeline run with another `model` is not tracked.
    - indexing: the `embedding_set -> vector_collection` lineage edge, for documents
      with an embedding set (the checkpoint of `IndexingService`, PostgreSQL only).

    Ingestion and reconciliation have no queue. A stage whose default configuration
    cannot be resolved (for example the serving model is not registered in this process)
    is omitted and logged once; the other stages are unaffected.

Embedding models
    `ragforge_serving_model_info{model}` is 1 for the model that serves.
    `ragforge_model_migrations{status}` counts migrations, and
    `ragforge_model_migration_documents{state}` says how far the index of the open one's
    candidate is: `indexed`, `quarantined`, or `pending`. All are zero without an open one.

Stored records (`ragforge_stored_records{kind}`)
    One of `versions` (document_versions), `normalizations` (normalized_documents),
    `chunk_sets`, `chunks`, `embedding_sets`, `vectors` (embedding_vectors),
    `lexical_index_sets`, `retrieval_runs`, `evaluation_runs`.

Events (all zero unless `RAGFORGE_EVENTS_ENABLED`)
    `ragforge_outbox_pending` counts due events no relay has published, and
    `ragforge_outbox_oldest_pending_seconds` is how long the oldest has been due.
    `ragforge_event_deliveries{consumer,status}` counts remembered deliveries. It is a
    gauge, because the relay deletes finished ones after `events_retention_seconds`.
    `ragforge_dead_letters_open{consumer}` counts dead letters awaiting a decision. A
    consumer's queue is its stage's backlog, whichever path will drain it.

Storage bytes (`ragforge_storage_bytes{layer}`)
    `bronze` is the sum of `document_versions.size_bytes` (original bytes; versions
    recorded before migration 0002 have no size), `silver` the sum of
    `normalized_documents.artifact_bytes`, `gold` the UTF-8 size of `chunks.text`,
    and `vectors` is `embedding_vectors` rows times dimension times 4 (float32). All
    four layers are supported by the schema. The records and bytes queries scan
    `chunks` and `embedding_vectors`, so they are cached longer (`storage_cache_seconds`).

Lakehouse (all zero until the lakehouse is used)
    Read from the control tables of migration 0010, never from Iceberg, so the API needs no
    `lakehouse` extra: `ragforge.lakehouse.ledger` is the only lakehouse module imported.
    `ragforge_lakehouse_pending_records{table}` counts records not exported to each history
    table. It scans the run and set tables, which grow without bound, so it is cached like
    the storage queries. State tables are replaced whole and have nothing to count.
    `ragforge_lakehouse_commits{state}` counts `retained` and `expired` commits, and
    `ragforge_lakehouse_evaluation_pins{status}` the pins by status.
    `ragforge_lakehouse_source_timestamp_seconds` is when the latest commit read PostgreSQL;
    it has no sample before the first commit. `ragforge_lakehouse_table_rows{table}`,
    `..._table_files{table}`, and `..._table_bytes{table}` describe the live data of that
    commit, not everything in the bucket, which also holds older snapshots and metadata.

Failure
    `collect()` never raises. On any database error it logs once (the error type
    only, since messages can contain the DSN) and yields just
    `ragforge_state_scrape_success 0` and `ragforge_state_scrape_duration_seconds`.
    Each refresh runs in one read-only transaction with `statement_timeout` set.
"""

import contextlib
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID
from weakref import WeakKeyDictionary

import structlog
from prometheus_client.metrics_core import CounterMetricFamily, GaugeMetricFamily, Metric
from prometheus_client.registry import REGISTRY, Collector, CollectorRegistry
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.embeddings.serving import promoted_model
from ragforge.lakehouse import ledger

logger = structlog.get_logger()
Family = GaugeMetricFamily | CounterMetricFamily

KNOWN_STAGES = (
    "ingestion",
    "normalization",
    "chunking",
    "lexical_indexing",
    "embedding",
    "indexing",
    "reconciliation",
    "lakehouse_sync",
    "lakehouse_evolution",
    "lakehouse_backfill",
    "lakehouse_maintenance",
    "lakehouse_validation",
)
"""Stages whose series are always exposed (as zero) so counters exist before first use."""
BACKLOG_STAGES = ("normalization", "chunking", "lexical_indexing", "embedding", "indexing")
DELIVERY_STATUSES = ("processing", "retrying", "processed", "dead")
RUN_STATUSES = ("succeeded", "failed")
LIFECYCLE_STATES = ("active", "deleted")
RECORD_KINDS = (
    "versions",
    "normalizations",
    "chunk_sets",
    "chunks",
    "embedding_sets",
    "vectors",
    "lexical_index_sets",
    "retrieval_runs",
    "evaluation_runs",
)
LAYERS = ("bronze", "silver", "gold", "vectors")
LAKEHOUSE_TABLES = (
    "documents",
    "corpus_sets",
    "normalized_documents",
    "chunks",
    "embeddings",
    "pipeline_facts",
    "evaluation_results",
)
"""The tables of `ragforge.lakehouse.tables`, which needs the `lakehouse` extra to import."""
COMMIT_STATES = ("retained", "expired")
PIN_STATUSES = ("pinned", "diverged", "released")
MIGRATION_STATUSES = ("building", "evaluated", "promoted", "rolled_back", "cancelled")
COVERAGE_STATES = ("indexed", "quarantined", "pending")

STATE_METRICS: tuple[str, ...] = (
    "ragforge_state_scrape_success",
    "ragforge_state_scrape_duration_seconds",
    "ragforge_pipeline_runs_finished_total",
    "ragforge_pipeline_runs_running",
    "ragforge_pipeline_runs_stalled",
    "ragforge_pipeline_oldest_running_seconds",
    "ragforge_pipeline_last_success_timestamp_seconds",
    "ragforge_pipeline_open_failures",
    "ragforge_stage_attempts_finished_total",
    "ragforge_stage_attempt_retries_total",
    "ragforge_quarantine_records_total",
    "ragforge_documents",
    "ragforge_stored_records",
    "ragforge_storage_bytes",
    "ragforge_backlog_documents",
    "ragforge_outbox_pending",
    "ragforge_outbox_oldest_pending_seconds",
    "ragforge_event_deliveries",
    "ragforge_dead_letters_open",
    "ragforge_lakehouse_pending_records",
    "ragforge_lakehouse_commits",
    "ragforge_lakehouse_source_timestamp_seconds",
    "ragforge_lakehouse_table_rows",
    "ragforge_lakehouse_table_files",
    "ragforge_lakehouse_table_bytes",
    "ragforge_lakehouse_evaluation_pins",
    "ragforge_serving_model_info",
    "ragforge_model_migrations",
    "ragforge_model_migration_documents",
)
"""Every sample name the collector can expose, exactly as exposed."""

_RUNS = """
SELECT COALESCE(stage, 'unknown') AS stage, status, count(*) AS runs,
    count(*) FILTER (
        WHERE status = 'running' AND started_at < now() - make_interval(secs => :stalled)
    ) AS stalled,
    EXTRACT(EPOCH FROM now() - min(started_at) FILTER (WHERE status = 'running')) AS oldest,
    EXTRACT(EPOCH FROM max(finished_at) FILTER (WHERE status = 'succeeded')) AS last_success
FROM pipeline_runs
GROUP BY 1, 2
"""
# The rule of RunHistory.failures(include_resolved=False): an input is open when its latest
# run of a stage failed and some run of that input recorded a failed attempt.
_OPEN_FAILURES = """
WITH latest AS (
    SELECT DISTINCT ON (stage, input_type, input_id) stage, input_type, input_id, status
    FROM pipeline_runs
    WHERE input_id IS NOT NULL AND stage IS NOT NULL
    ORDER BY stage, input_type, input_id, started_at DESC, run_id DESC
)
SELECT l.stage, count(*) AS failures
FROM latest l
WHERE l.status = 'failed' AND EXISTS (
    SELECT 1 FROM pipeline_runs r JOIN stage_attempts a
        ON a.run_id = r.run_id AND a.status = 'failed'
    WHERE r.stage = l.stage AND r.input_type = l.input_type AND r.input_id = l.input_id
)
GROUP BY l.stage
"""
_ATTEMPTS = """
SELECT COALESCE(stage, 'unknown') AS stage, status, count(*) AS attempts,
    count(*) FILTER (WHERE attempt_number > 1) AS retries
FROM stage_attempts
GROUP BY 1, 2
"""
_QUARANTINE = (
    "SELECT COALESCE(stage, 'unknown') AS stage, count(*) FROM quarantine_records GROUP BY 1"
)
_DOCUMENTS = "SELECT lifecycle_state, count(*) FROM documents GROUP BY 1"
_BACKLOG = """
WITH cfg AS (
    SELECT t.mime_type, t.fingerprint
    FROM unnest(CAST(:mimes AS text[]), CAST(:fingerprints AS text[])) AS t(mime_type, fingerprint)
), per_document AS (
    SELECT n.normalization_id, cs.chunk_set_id, es.embedding_set_id,
        EXISTS (
            SELECT 1 FROM quarantine_records q WHERE q.version_id = v.version_id
                AND q.stage = 'normalization' AND q.fingerprint = cfg.fingerprint
        ) AS normalization_quarantined,
        EXISTS (
            SELECT 1 FROM quarantine_records q WHERE q.version_id = v.version_id
                AND q.normalization_id = n.normalization_id AND q.stage = 'chunking'
                AND q.fingerprint = CAST(:chunking AS text)
        ) AS chunking_quarantined,
        EXISTS (
            SELECT 1 FROM quarantine_records q WHERE q.version_id = v.version_id
                AND q.chunk_set_id = cs.chunk_set_id AND q.stage = 'embedding'
                AND q.fingerprint = CAST(:embedding AS text)
        ) AS embedding_quarantined,
        EXISTS (
            SELECT 1 FROM lexical_index_sets li
            WHERE li.chunk_set_id = cs.chunk_set_id AND li.analyzer = :analyzer
        ) AS lexical_indexed,
        EXISTS (
            SELECT 1 FROM lineage_edges l WHERE l.parent_type = 'embedding_set'
                AND l.parent_id = CAST(es.embedding_set_id AS text)
                AND l.child_type = 'vector_collection' AND l.transformation = :transformation
        ) AS vector_indexed
    FROM documents d
    JOIN document_versions v
        ON v.document_id = d.document_id AND v.version_id = d.current_version_id
    LEFT JOIN cfg ON cfg.mime_type = v.mime_type
    LEFT JOIN normalized_documents n
        ON n.version_id = v.version_id AND n.fingerprint = cfg.fingerprint
    LEFT JOIN chunk_sets cs
        ON cs.normalization_id = n.normalization_id AND cs.fingerprint = CAST(:chunking AS text)
    LEFT JOIN embedding_sets es
        ON es.chunk_set_id = cs.chunk_set_id AND es.fingerprint = CAST(:embedding AS text)
    WHERE d.lifecycle_state = 'active'
)
SELECT
    count(*) FILTER (
        WHERE normalization_id IS NULL AND NOT normalization_quarantined
    ) AS normalization,
    count(*) FILTER (
        WHERE normalization_id IS NOT NULL AND chunk_set_id IS NULL AND NOT chunking_quarantined
    ) AS chunking,
    count(*) FILTER (WHERE chunk_set_id IS NOT NULL AND NOT lexical_indexed) AS lexical_indexing,
    count(*) FILTER (
        WHERE chunk_set_id IS NOT NULL AND embedding_set_id IS NULL AND NOT embedding_quarantined
    ) AS embedding,
    count(*) FILTER (WHERE embedding_set_id IS NOT NULL AND NOT vector_indexed) AS indexing
FROM per_document
"""
_OUTBOX = """
SELECT count(*), COALESCE(EXTRACT(EPOCH FROM now() - min(available_at)), 0)
FROM event_outbox WHERE published_at IS NULL AND available_at <= now()
"""
_DELIVERIES = "SELECT consumer, status, count(*) FROM event_deliveries GROUP BY 1, 2"
_DEAD_LETTERS = "SELECT consumer, count(*) FROM dead_letters WHERE status = 'open' GROUP BY 1"
_STORAGE = """
SELECT 'versions' AS kind, count(*) AS records, COALESCE(sum(size_bytes), 0) AS bytes
FROM document_versions
UNION ALL SELECT 'normalizations', count(*), COALESCE(sum(artifact_bytes), 0)
FROM normalized_documents
UNION ALL SELECT 'chunk_sets', count(*), 0 FROM chunk_sets
UNION ALL SELECT 'chunks', count(*), COALESCE(sum(octet_length(text)), 0) FROM chunks
UNION ALL SELECT 'embedding_sets', count(*), 0 FROM embedding_sets
UNION ALL SELECT 'vectors', count(*), COALESCE(sum(CAST(dimension AS bigint)), 0) * 4
FROM embedding_vectors
UNION ALL SELECT 'lexical_index_sets', count(*), 0 FROM lexical_index_sets
UNION ALL SELECT 'retrieval_runs', count(*), 0 FROM retrieval_runs
UNION ALL SELECT 'evaluation_runs', count(*), 0 FROM evaluation_runs
"""
_LAKEHOUSE_COMMITS = """
SELECT CASE WHEN expired_at IS NULL THEN 'retained' ELSE 'expired' END, count(*)
FROM lakehouse_commits GROUP BY 1
"""
_LAKEHOUSE_HEAD = """
SELECT EXTRACT(EPOCH FROM c.source_time), t.table_name, t.row_count, t.file_count, t.total_bytes
FROM lakehouse_commits c JOIN lakehouse_commit_tables t ON t.commit_id = c.commit_id
WHERE c.commit_id = (SELECT max(commit_id) FROM lakehouse_commits)
"""
_LAKEHOUSE_PINS = "SELECT status, count(*) FROM lakehouse_evaluation_pins GROUP BY 1"
_MIGRATIONS = "SELECT status, count(*) FROM model_migrations GROUP BY 1"
_OPEN_CANDIDATE = """
SELECT candidate_model_id FROM model_migrations WHERE status IN ('building', 'evaluated')
"""
# Counts documents, where the migration itself counts the one chunk set retrieval uses of each.
_CANDIDATE_COVERAGE = """
WITH per_document AS (
    SELECT s.document_id,
        bool_or(EXISTS (
            SELECT 1 FROM lineage_edges l WHERE l.parent_type = 'embedding_set'
                AND l.parent_id = CAST(e.embedding_set_id AS text)
                AND l.child_type = 'vector_collection' AND l.transformation = :transformation
        )) AS indexed,
        bool_or(EXISTS (
            SELECT 1 FROM quarantine_records q WHERE q.chunk_set_id = s.chunk_set_id
                AND q.stage = 'embedding' AND q.fingerprint = CAST(:embedding AS text)
        )) AS quarantined
    FROM chunk_sets s
    JOIN documents d ON d.document_id = s.document_id AND d.current_version_id = s.version_id
        AND d.lifecycle_state = 'active'
    LEFT JOIN embedding_sets e
        ON e.chunk_set_id = s.chunk_set_id AND e.fingerprint = CAST(:embedding AS text)
    WHERE s.fingerprint = CAST(:chunking AS text)
    GROUP BY s.document_id
)
SELECT count(*) FILTER (WHERE indexed), count(*) FILTER (WHERE NOT indexed AND quarantined),
    count(*) FILTER (WHERE NOT indexed AND NOT quarantined)
FROM per_document
"""
_KIND_LAYER = {
    "versions": "bronze",
    "normalizations": "silver",
    "chunks": "gold",
    "vectors": "vectors",
}


@dataclass(frozen=True)
class _Defaults:
    """Fingerprints of the default stage configurations; None when one cannot be resolved.

    `embedding` has the fingerprint of every registered model by its ID, because which one
    serves can change while the process runs. `model` is the configured default's ID.
    """

    mimes: tuple[str, ...] = ()
    normalization: tuple[str, ...] = ()
    chunking: str | None = None
    analyzer: str | None = None
    embedding: Mapping[UUID, str] = field(default_factory=dict)
    models: Mapping[UUID, str] = field(default_factory=dict)
    model: UUID | None = None
    transformation: str = ""


@dataclass(frozen=True)
class _TableSize:
    rows: int = 0
    files: int = 0
    bytes: int = 0


@dataclass(frozen=True)
class _Lakehouse:
    commits: Mapping[str, int] = field(default_factory=dict)
    source_time: float | None = None
    tables: Mapping[str, _TableSize] = field(default_factory=dict)
    pins: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Operations:
    runs: Mapping[tuple[str, str], int] = field(default_factory=dict)
    running: Mapping[str, int] = field(default_factory=dict)
    stalled: Mapping[str, int] = field(default_factory=dict)
    oldest: Mapping[str, float] = field(default_factory=dict)
    last_success: Mapping[str, float] = field(default_factory=dict)
    open_failures: Mapping[str, int] = field(default_factory=dict)
    attempts: Mapping[tuple[str, str], int] = field(default_factory=dict)
    retries: Mapping[str, int] = field(default_factory=dict)
    quarantine: Mapping[str, int] = field(default_factory=dict)
    documents: Mapping[str, int] = field(default_factory=dict)
    backlog: Mapping[str, int] = field(default_factory=dict)
    outbox_pending: int = 0
    outbox_oldest: float = 0.0
    deliveries: Mapping[tuple[str, str], int] = field(default_factory=dict)
    dead_letters: Mapping[str, int] = field(default_factory=dict)
    lakehouse: _Lakehouse = field(default_factory=_Lakehouse)
    serving_model: str | None = None
    migrations: Mapping[str, int] = field(default_factory=dict)
    migration_documents: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Storage:
    """The results of the queries that scan large tables, which are cached longer."""

    records: Mapping[str, int] = field(default_factory=dict)
    bytes: Mapping[str, int] = field(default_factory=dict)
    lakehouse_pending: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _View:
    success: bool
    duration: float
    operations: _Operations
    storage: _Storage


def _default_configurations(settings: Settings) -> _Defaults:
    """Resolve the fingerprints the stages' checkpoints use, without touching any store.

    Each stage resolves independently: a failure drops that stage (and what depends on
    it) from the backlog and is logged once per collector by the caller.
    """

    from ragforge.domain.identity import configuration_fingerprint
    from ragforge.embeddings.embedding_sets import embedding_configuration, model_identity
    from ragforge.embeddings.indexing import TRANSFORMATION
    from ragforge.embeddings.models import default_registry as embedders
    from ragforge.embeddings.validation import DEFAULT_INPUT_RULES, DEFAULT_VECTOR_RULES
    from ragforge.processing.chunking.chunk_sets import chunking_configuration
    from ragforge.processing.chunking.chunkers import ChunkingParameters
    from ragforge.processing.chunking.chunkers import default_registry as chunkers
    from ragforge.processing.chunking.tokenizers import DEFAULT_TOKENIZER
    from ragforge.processing.chunking.validation import DEFAULT_CHUNK_RULES
    from ragforge.processing.normalization import normalization_fingerprint
    from ragforge.processing.parsers import default_registry as parsers
    from ragforge.processing.validation import DEFAULT_RULES
    from ragforge.retrieval.analyzer import DEFAULT_ANALYZER

    mimes: list[str] = []
    prints: list[str] = []
    try:
        parser_registry = parsers()
        for info in parser_registry.describe():
            for mime in info.default_for:
                mimes.append(mime)
                prints.append(
                    normalization_fingerprint(parser_registry.resolve(mime), DEFAULT_RULES)
                )
    except Exception as error:
        logger.warning(
            "state_defaults_unavailable", stage="normalization", error_type=type(error).__name__
        )
        mimes, prints = [], []
    chunking: str | None = None
    try:
        chunking = configuration_fingerprint(
            chunking_configuration(
                chunkers().resolve(),
                DEFAULT_TOKENIZER,
                ChunkingParameters.with_defaults(),
                DEFAULT_CHUNK_RULES,
            )
        )
    except Exception as error:
        logger.warning(
            "state_defaults_unavailable", stage="chunking", error_type=type(error).__name__
        )
    analyzer: str | None = DEFAULT_ANALYZER.analyzer_version
    embedding: dict[UUID, str] = {}
    names: dict[UUID, str] = {}
    default: UUID | None = None
    try:
        registry = embedders(settings)
        for model in registry.models():
            identity = model_identity(model)
            names[identity] = model.model
            embedding[identity] = configuration_fingerprint(
                embedding_configuration(model, DEFAULT_INPUT_RULES, DEFAULT_VECTOR_RULES)
            )
        default = model_identity(registry.resolve())
    except Exception as error:
        logger.warning(
            "state_defaults_unavailable", stage="embedding", error_type=type(error).__name__
        )
    return _Defaults(
        tuple(mimes), tuple(prints), chunking, analyzer, embedding, names, default, TRANSFORMATION
    )


def _int(value: object) -> int:
    return int(value) if value is not None else 0  # type: ignore[call-overload]


def _float(value: object) -> float:
    return float(value) if value is not None else 0.0  # type: ignore[arg-type]


def _add(totals: dict[str, int], key: str, amount: int) -> None:
    totals[key] = totals.get(key, 0) + amount


class StateCollector(Collector):
    """Exposes PostgreSQL-derived operational metrics; see the module docstring.

    Results are cached: `cache_seconds` for run, attempt, quarantine, document,
    backlog, and lakehouse commit queries, and at least `storage_cache_seconds` for the
    storage queries that scan the chunk and vector tables and for the lakehouse's pending
    records. A failed refresh is cached for `cache_seconds`.
    """

    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        *,
        cache_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        statement_timeout_seconds: float = 5.0,
        storage_cache_seconds: float = 60.0,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.cache_seconds = cache_seconds
        self.storage_cache_seconds = max(cache_seconds, storage_cache_seconds)
        self.statement_timeout_ms = max(1, int(statement_timeout_seconds * 1000))
        self._clock = clock
        self._lock = threading.Lock()
        self._defaults: _Defaults | None = None
        self._operations: _Operations | None = None
        self._operations_expires = 0.0
        self._storage: _Storage | None = None
        self._storage_expires = 0.0
        self._failed_until = 0.0
        self._duration = 0.0
        self._warned = False
        self._unregistered = False

    def describe(self) -> Iterable[Metric]:
        """Metric families without samples. Never queries the database."""

        return list(_families().values())

    def collect(self) -> Iterable[Metric]:
        """Metric families from the cached or freshly queried state; never raises."""

        view = self._view()
        success = GaugeMetricFamily(
            "ragforge_state_scrape_success", "1 when every state query succeeded, else 0"
        )
        success.add_metric([], 1.0 if view.success else 0.0)
        duration = GaugeMetricFamily(
            "ragforge_state_scrape_duration_seconds", "Seconds spent querying PostgreSQL state"
        )
        duration.add_metric([], view.duration)
        yield success
        yield duration
        if view.success:
            yield from _samples(view.operations, view.storage)

    def _view(self) -> _View:
        with self._lock:
            now = self._clock()
            if self._operations is None and now < self._failed_until:
                return _View(False, self._duration, _Operations(), _Storage())
            refresh_operations = self._operations is None or now >= self._operations_expires
            refresh_storage = self._storage is None or now >= self._storage_expires
            if refresh_operations or refresh_storage:
                self._refresh(now, refresh_operations, refresh_storage)
            if self._operations is None or self._storage is None:
                return _View(False, self._duration, _Operations(), _Storage())
            return _View(True, self._duration, self._operations, self._storage)

    def _refresh(self, now: float, operations: bool, storage: bool) -> None:
        started = time.perf_counter()
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SET TRANSACTION READ ONLY"))
                connection.execute(
                    text(
                        "SELECT set_config('statement_timeout', :ms, true), "
                        "set_config('lock_timeout', :ms, true)"
                    ),
                    {"ms": str(self.statement_timeout_ms)},
                )
                loaded_operations = self._load_operations(connection) if operations else None
                loaded_storage = _load_storage(connection) if storage else None
        except Exception as error:
            self._duration = time.perf_counter() - started
            self._operations = self._storage = None
            self._failed_until = now + self.cache_seconds
            if not self._warned:
                self._warned = True
                logger.warning("state_metrics_unavailable", error_type=type(error).__name__)
            return
        self._duration = time.perf_counter() - started
        self._warned = False
        if loaded_operations is not None:
            self._operations = loaded_operations
            self._operations_expires = now + self.cache_seconds
        if loaded_storage is not None:
            self._storage = loaded_storage
            self._storage_expires = now + self.storage_cache_seconds

    def _load_operations(self, connection: Connection) -> _Operations:
        stalled_seconds = self.settings.stalled_run_seconds
        runs: dict[tuple[str, str], int] = {}
        running: dict[str, int] = {}
        stalled: dict[str, int] = {}
        oldest: dict[str, float] = {}
        last_success: dict[str, float] = {}
        for row in connection.execute(text(_RUNS), {"stalled": stalled_seconds}):
            stage, status = str(row[0]), str(row[1])
            runs[(stage, status)] = _int(row[2])
            if status == "running":
                running[stage] = _int(row[2])
                stalled[stage] = _int(row[3])
                oldest[stage] = max(0.0, _float(row[4]))
            elif status == "succeeded" and row[5] is not None:
                last_success[stage] = _float(row[5])
        attempts: dict[tuple[str, str], int] = {}
        retries: dict[str, int] = {}
        for row in connection.execute(text(_ATTEMPTS)):
            stage, status = str(row[0]), str(row[1])
            attempts[(stage, status)] = _int(row[2])
            _add(retries, stage, _int(row[3]))
        pending, oldest_pending = connection.execute(text(_OUTBOX)).one()
        if self._defaults is None:
            self._defaults = _default_configurations(self.settings)
        promoted = promoted_model(connection)
        serving = promoted[0] if promoted else self._defaults.model
        if serving is not None and serving not in self._defaults.embedding:
            if not self._unregistered:
                logger.warning("serving_model_unregistered", model_id=str(serving))
            self._unregistered = True
        else:
            self._unregistered = False
        return _Operations(
            runs=runs,
            running=running,
            stalled=stalled,
            oldest=oldest,
            last_success=last_success,
            open_failures={
                str(row[0]): _int(row[1]) for row in connection.execute(text(_OPEN_FAILURES))
            },
            attempts=attempts,
            retries=retries,
            quarantine={str(row[0]): _int(row[1]) for row in connection.execute(text(_QUARANTINE))},
            documents={str(row[0]): _int(row[1]) for row in connection.execute(text(_DOCUMENTS))},
            backlog=_load_backlog(connection, self._defaults, serving),
            outbox_pending=_int(pending),
            outbox_oldest=_float(oldest_pending),
            deliveries={
                (str(row[0]), str(row[1])): _int(row[2])
                for row in connection.execute(text(_DELIVERIES))
            },
            dead_letters={
                str(row[0]): _int(row[1]) for row in connection.execute(text(_DEAD_LETTERS))
            },
            lakehouse=_load_lakehouse(connection),
            serving_model=promoted[1]
            if promoted
            else self._defaults.models.get(serving)
            if serving
            else None,
            migrations={str(row[0]): _int(row[1]) for row in connection.execute(text(_MIGRATIONS))},
            migration_documents=_load_migration(connection, self._defaults),
        )


def _load_backlog(
    connection: Connection, defaults: _Defaults, model: UUID | None
) -> dict[str, int]:
    """Documents due per stage, with `model` for embedding and indexing."""

    if not defaults.normalization:
        return {}
    embedding = defaults.embedding.get(model) if model else None
    row = connection.execute(
        text(_BACKLOG),
        {
            "mimes": list(defaults.mimes),
            "fingerprints": list(defaults.normalization),
            "chunking": defaults.chunking or "",
            "analyzer": defaults.analyzer or "",
            "embedding": embedding or "",
            "transformation": defaults.transformation,
        },
    ).one()
    counts = dict(zip(BACKLOG_STAGES, (_int(value) for value in row), strict=True))
    resolved = {"normalization"}
    if defaults.chunking:
        resolved |= {"chunking"}
        if defaults.analyzer:
            resolved.add("lexical_indexing")
        if embedding:
            resolved |= {"embedding", "indexing"}
    return {stage: count for stage, count in counts.items() if stage in resolved}


def _load_migration(connection: Connection, defaults: _Defaults) -> dict[str, int]:
    """How far the open migration's candidate index is; empty without an open migration."""

    candidate = connection.scalar(text(_OPEN_CANDIDATE))
    embedding = defaults.embedding.get(candidate) if candidate else None
    if embedding is None or defaults.chunking is None:
        return {}
    row = connection.execute(
        text(_CANDIDATE_COVERAGE),
        {
            "chunking": defaults.chunking,
            "embedding": embedding,
            "transformation": defaults.transformation,
        },
    ).one()
    return dict(zip(COVERAGE_STATES, (_int(value) for value in row), strict=True))


def _load_storage(connection: Connection) -> _Storage:
    records: dict[str, int] = {}
    sizes: dict[str, int] = {layer: 0 for layer in LAYERS}
    for row in connection.execute(text(_STORAGE)):
        kind = str(row[0])
        records[kind] = _int(row[1])
        if kind in _KIND_LAYER:
            sizes[_KIND_LAYER[kind]] = _int(row[2])
    return _Storage(records, sizes, ledger.pending_counts(connection))


def _load_lakehouse(connection: Connection) -> _Lakehouse:
    source_time: float | None = None
    tables: dict[str, _TableSize] = {}
    for row in connection.execute(text(_LAKEHOUSE_HEAD)):
        source_time = _float(row[0])
        tables[str(row[1])] = _TableSize(_int(row[2]), _int(row[3]), _int(row[4]))
    return _Lakehouse(
        commits={str(row[0]): _int(row[1]) for row in connection.execute(text(_LAKEHOUSE_COMMITS))},
        source_time=source_time,
        tables=tables,
        pins={str(row[0]): _int(row[1]) for row in connection.execute(text(_LAKEHOUSE_PINS))},
    )


def _families() -> dict[str, Family]:
    stage = ["stage"]
    families: list[Family] = [
        GaugeMetricFamily("ragforge_state_scrape_success", "1 when every state query succeeded"),
        GaugeMetricFamily("ragforge_state_scrape_duration_seconds", "Seconds spent querying"),
        CounterMetricFamily(
            "ragforge_pipeline_runs_finished",
            "Pipeline runs that finished",
            labels=["stage", "status"],
        ),
        GaugeMetricFamily("ragforge_pipeline_runs_running", "Runs still running", labels=stage),
        GaugeMetricFamily(
            "ragforge_pipeline_runs_stalled",
            "Runs running longer than the stall limit",
            labels=stage,
        ),
        GaugeMetricFamily(
            "ragforge_pipeline_oldest_running_seconds",
            "Age of the oldest running run",
            labels=stage,
        ),
        GaugeMetricFamily(
            "ragforge_pipeline_last_success_timestamp_seconds",
            "Unix time the last succeeded run finished",
            labels=stage,
        ),
        GaugeMetricFamily(
            "ragforge_pipeline_open_failures",
            "Inputs whose latest run of the stage failed",
            labels=stage,
        ),
        CounterMetricFamily(
            "ragforge_stage_attempts_finished",
            "Stage attempts that finished",
            labels=["stage", "status"],
        ),
        CounterMetricFamily(
            "ragforge_stage_attempt_retries", "Attempts after the first of a run", labels=stage
        ),
        CounterMetricFamily("ragforge_quarantine_records", "Quarantine records", labels=stage),
        GaugeMetricFamily(
            "ragforge_documents", "Documents by lifecycle state", labels=["lifecycle_state"]
        ),
        GaugeMetricFamily("ragforge_stored_records", "Rows per artifact kind", labels=["kind"]),
        GaugeMetricFamily("ragforge_storage_bytes", "Stored bytes per layer", labels=["layer"]),
        GaugeMetricFamily(
            "ragforge_backlog_documents",
            "Active documents ready for a stage without a finished output",
            labels=stage,
        ),
        GaugeMetricFamily("ragforge_outbox_pending", "Due events not yet published"),
        GaugeMetricFamily(
            "ragforge_outbox_oldest_pending_seconds", "How long the oldest due event has waited"
        ),
        GaugeMetricFamily(
            "ragforge_event_deliveries",
            "Remembered event deliveries",
            labels=["consumer", "status"],
        ),
        GaugeMetricFamily(
            "ragforge_dead_letters_open", "Dead letters awaiting a decision", labels=["consumer"]
        ),
        GaugeMetricFamily(
            "ragforge_lakehouse_pending_records",
            "Control-plane records not exported to the lakehouse yet",
            labels=["table"],
        ),
        GaugeMetricFamily("ragforge_lakehouse_commits", "Lakehouse commits", labels=["state"]),
        GaugeMetricFamily(
            "ragforge_lakehouse_source_timestamp_seconds",
            "Unix time the latest lakehouse commit read PostgreSQL",
        ),
        GaugeMetricFamily(
            "ragforge_lakehouse_table_rows", "Rows as of the latest commit", labels=["table"]
        ),
        GaugeMetricFamily(
            "ragforge_lakehouse_table_files",
            "Data files as of the latest commit",
            labels=["table"],
        ),
        GaugeMetricFamily(
            "ragforge_lakehouse_table_bytes",
            "Data file bytes as of the latest commit",
            labels=["table"],
        ),
        GaugeMetricFamily(
            "ragforge_lakehouse_evaluation_pins", "Evaluation pins", labels=["status"]
        ),
        GaugeMetricFamily(
            "ragforge_serving_model_info",
            "Always 1; labelled with the embedding model that serves",
            labels=["model"],
        ),
        GaugeMetricFamily(
            "ragforge_model_migrations", "Embedding model migrations", labels=["status"]
        ),
        GaugeMetricFamily(
            "ragforge_model_migration_documents",
            "Documents by their state in the open migration's candidate index",
            labels=["state"],
        ),
    ]
    return {family.name: family for family in families}


def _samples(operations: _Operations, storage: _Storage) -> list[Family]:
    families = _families()
    stages = sorted({*KNOWN_STAGES, *(key[0] for key in operations.runs)})
    attempt_stages = sorted({*KNOWN_STAGES, *(key[0] for key in operations.attempts)})
    finished = families["ragforge_pipeline_runs_finished"]
    for stage in stages:
        for status in RUN_STATUSES:
            finished.add_metric([stage, status], operations.runs.get((stage, status), 0))
        families["ragforge_pipeline_runs_running"].add_metric(
            [stage], operations.running.get(stage, 0)
        )
        families["ragforge_pipeline_runs_stalled"].add_metric(
            [stage], operations.stalled.get(stage, 0)
        )
        families["ragforge_pipeline_oldest_running_seconds"].add_metric(
            [stage], operations.oldest.get(stage, 0.0)
        )
        if stage in operations.last_success:
            families["ragforge_pipeline_last_success_timestamp_seconds"].add_metric(
                [stage], operations.last_success[stage]
            )
    for stage in sorted({*KNOWN_STAGES, *operations.open_failures}):
        families["ragforge_pipeline_open_failures"].add_metric(
            [stage], operations.open_failures.get(stage, 0)
        )
    for stage in attempt_stages:
        for status in RUN_STATUSES:
            families["ragforge_stage_attempts_finished"].add_metric(
                [stage, status], operations.attempts.get((stage, status), 0)
            )
        families["ragforge_stage_attempt_retries"].add_metric(
            [stage], operations.retries.get(stage, 0)
        )
    for stage in sorted({*KNOWN_STAGES, *operations.quarantine}):
        families["ragforge_quarantine_records"].add_metric(
            [stage], operations.quarantine.get(stage, 0)
        )
    for state in sorted({*LIFECYCLE_STATES, *operations.documents}):
        families["ragforge_documents"].add_metric([state], operations.documents.get(state, 0))
    for kind in RECORD_KINDS:
        families["ragforge_stored_records"].add_metric([kind], storage.records.get(kind, 0))
    for layer in LAYERS:
        families["ragforge_storage_bytes"].add_metric([layer], storage.bytes.get(layer, 0))
    for stage in BACKLOG_STAGES:
        if stage in operations.backlog:
            families["ragforge_backlog_documents"].add_metric([stage], operations.backlog[stage])
    families["ragforge_outbox_pending"].add_metric([], operations.outbox_pending)
    families["ragforge_outbox_oldest_pending_seconds"].add_metric([], operations.outbox_oldest)
    # A consumer is named after its stage, and the stages with a backlog have one each.
    for consumer in sorted({*BACKLOG_STAGES, *operations.dead_letters}):
        for status in DELIVERY_STATUSES:
            families["ragforge_event_deliveries"].add_metric(
                [consumer, status], operations.deliveries.get((consumer, status), 0)
            )
        families["ragforge_dead_letters_open"].add_metric(
            [consumer], operations.dead_letters.get(consumer, 0)
        )
    lakehouse = operations.lakehouse
    for source in ledger.SOURCES:
        families["ragforge_lakehouse_pending_records"].add_metric(
            [source.table], storage.lakehouse_pending.get(source.table, 0)
        )
    for state in COMMIT_STATES:
        families["ragforge_lakehouse_commits"].add_metric([state], lakehouse.commits.get(state, 0))
    if lakehouse.source_time is not None:
        families["ragforge_lakehouse_source_timestamp_seconds"].add_metric(
            [], lakehouse.source_time
        )
    for table in sorted({*LAKEHOUSE_TABLES, *lakehouse.tables}):
        size = lakehouse.tables.get(table, _TableSize())
        families["ragforge_lakehouse_table_rows"].add_metric([table], size.rows)
        families["ragforge_lakehouse_table_files"].add_metric([table], size.files)
        families["ragforge_lakehouse_table_bytes"].add_metric([table], size.bytes)
    for status in PIN_STATUSES:
        families["ragforge_lakehouse_evaluation_pins"].add_metric(
            [status], lakehouse.pins.get(status, 0)
        )
    if operations.serving_model is not None:
        families["ragforge_serving_model_info"].add_metric([operations.serving_model], 1)
    for status in MIGRATION_STATUSES:
        families["ragforge_model_migrations"].add_metric(
            [status], operations.migrations.get(status, 0)
        )
    for state in COVERAGE_STATES:
        families["ragforge_model_migration_documents"].add_metric(
            [state], operations.migration_documents.get(state, 0)
        )
    del (
        families["ragforge_state_scrape_success"],
        families["ragforge_state_scrape_duration_seconds"],
    )
    return list(families.values())


_registered: "WeakKeyDictionary[CollectorRegistry, StateCollector]" = WeakKeyDictionary()
_registration_lock = threading.Lock()


def register_state_metrics(
    engine: Engine, settings: Settings, registry: CollectorRegistry = REGISTRY, **options: Any
) -> StateCollector:
    """Register a `StateCollector` on `registry`, replacing the one registered earlier.

    Safe to call repeatedly, as when tests build many apps. `options` are the
    collector's keyword arguments (`cache_seconds`, `clock`, ...).
    """

    with _registration_lock:
        unregister_state_metrics(registry)
        collector = StateCollector(engine, settings, **options)
        registry.register(collector)
        _registered[registry] = collector
        return collector


def unregister_state_metrics(registry: CollectorRegistry = REGISTRY) -> None:
    """Remove the collector `register_state_metrics` put on `registry`, if any."""

    collector = _registered.pop(registry, None)
    if collector is not None:
        with contextlib.suppress(KeyError):
            registry.unregister(collector)
