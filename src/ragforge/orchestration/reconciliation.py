"""Find, and optionally repair, divergence between metadata and the stores it describes.

PostgreSQL is authoritative (ADR-001): Bronze and Silver objects, the lexical
index, and Qdrant collections must agree with it. Reconciliation compares them
and, with `repair`, restores each store from authoritative state:

- runs still `running` after `abandoned_run_seconds` are marked failed;
- missing or damaged Bronze objects are restored from their filesystem source
  when it still has the recorded digest, and Silver artifacts are regenerated
  from Bronze when the configuration still yields the recorded fingerprint;
- lexical index sets whose postings vanished are rebuilt;
- missing or mismatched points are re-indexed, and points of deleted documents,
  superseded versions, or unknown chunk sets are deleted;
- garbage: embedding and lexical index sets of deleted documents or superseded
  versions, unchanged for `garbage_retention_seconds`, are deleted, then the
  vectors and lexical texts no remaining set references (ADR-015).

Orphan objects and unknown collections are only reported. Each pass is one
`reconciliation` run whose findings are stored in `reconciliation_reports`.
"""

import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime
from functools import partial
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import orjson
import structlog
from pydantic import BaseModel, Field
from qdrant_client import models
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.errors import NotFoundError
from ragforge.ingestion.service import readable_source
from ragforge.observability import (
    observe_object,
    observe_vector,
    record_abandoned,
    record_finding,
    record_repair,
)
from ragforge.observability.tracing import span
from ragforge.orchestration.pipeline import Services
from ragforge.processing.stage import Outcome, is_transient, persistable_message, run_stage, succeed
from ragforge.storage.garbage import GarbageCollector
from ragforge.storage.objects import split_uri
from ragforge.storage.runs import RunSubject

STAGE = "reconciliation"
SCROLL_PAGE = 1024
DELETE_BATCH = 1024
ABANDONED_MESSAGE = "Run was abandoned while running; reconciliation marked it failed."
Check = Literal["runs", "objects", "lexical", "vectors", "garbage"]
# Garbage last: stale points are purged before their embedding sets are collected.
CHECKS: tuple[Check, ...] = ("runs", "objects", "lexical", "vectors", "garbage")
FindingKind = Literal[
    "abandoned_run",
    "missing_object",
    "damaged_object",
    "orphan_object",
    "missing_lexical_texts",
    "missing_collection",
    "missing_points",
    "mismatched_points",
    "unexpected_points",
    "stale_points",
    "unknown_points",
    "unknown_collection",
    "inactive_embedding_set",
    "inactive_lexical_index_set",
    "unreferenced_vectors",
    "unreferenced_lexical_texts",
]
logger = structlog.get_logger()


class Finding(BaseModel):
    kind: FindingKind
    subject_type: str
    subject_id: str
    document_id: UUID | None = None
    count: int = Field(default=1, ge=1)
    detail: str
    repairable: bool
    repaired: bool = False
    repair_error: str | None = None


class ReconciliationReport(BaseModel):
    run_id: UUID
    correlation_id: UUID | None = None
    repair: bool
    finding_count: int
    repaired_count: int
    findings: list[Finding]
    created_at: datetime | None = None

    @property
    def clean(self) -> bool:
        return self.finding_count == 0


class _Repair:
    """A finding together with the action that repairs it."""

    def __init__(self, finding: Finding, action: Callable[[], object] | None) -> None:
        self.finding = finding
        self.action = action


class Reconciler:
    def __init__(
        self,
        services: Services,
        settings: Settings,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.services = services
        self.settings = settings
        self.sleep = sleep

    @property
    def engine(self) -> Engine:
        return self.services.engine

    def reconcile(
        self,
        *,
        repair: bool = False,
        checks: Iterable[Check] = CHECKS,
        abandoned_after_seconds: int | None = None,
        garbage_retention_seconds: int | None = None,
        correlation_id: UUID | None = None,
    ) -> ReconciliationReport:
        """Run the selected checks in order; with `repair`, repair what each finds.

        Repairs are idempotent, so a retried or repeated pass converges.
        """

        selected = [check for check in CHECKS if check in set(checks)]
        if not selected:
            raise ValueError(f"choose at least one check of {', '.join(CHECKS)}")
        threshold = (
            self.settings.abandoned_run_seconds
            if abandoned_after_seconds is None
            else abandoned_after_seconds
        )
        retention = (
            self.settings.garbage_retention_seconds
            if garbage_retention_seconds is None
            else garbage_retention_seconds
        )
        if retention < 0:
            raise ValueError("garbage_retention_seconds must be non-negative")
        findings: list[Finding] = []

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            findings.clear()
            for check in selected:
                with span(
                    f"reconciliation.{check}", {"ragforge.check": check, "ragforge.repair": repair}
                ) as current:
                    found = repaired_here = 0
                    for item in self._check(check, threshold, retention, run):
                        finding = self._settle(item, repair)
                        findings.append(finding)
                        found += 1
                        repaired_here += finding.repaired
                    current.set_attributes(
                        {"ragforge.findings": found, "ragforge.repaired": repaired_here}
                    )
            repaired = sum(finding.repaired for finding in findings)
            with self.engine.begin() as connection:
                connection.execute(
                    text(
                        "INSERT INTO reconciliation_reports (run_id, repair, finding_count, "
                        "repaired_count, findings) VALUES (:run, :repair, :found, :repaired, "
                        "CAST(:findings AS jsonb))"
                    ),
                    {
                        "run": run,
                        "repair": repair,
                        "found": len(findings),
                        "repaired": repaired,
                        "findings": orjson.dumps(
                            [finding.model_dump(mode="json") for finding in findings]
                        ).decode(),
                    },
                )
                succeed(
                    connection, run, attempt_id, started, "created" if repaired else "unchanged", 0
                )
            return "created" if repaired else "unchanged"

        execution = run_stage(
            self.engine,
            STAGE,
            attempt,
            max_attempts=self.settings.reconciliation_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("corpus", ",".join(selected)),
            context={"checks": ",".join(selected), "repair": str(repair).lower()},
        )
        report = self.report(execution.run_id)
        logger.info(
            "reconciliation_finished",
            findings=report.finding_count,
            repaired=report.repaired_count,
            repair=repair,
        )
        return report

    def report(self, run: UUID) -> ReconciliationReport:
        reports = self._reports("WHERE r.run_id = :run", {"run": run, "limit": 1})
        if not reports:
            raise NotFoundError("Reconciliation report", run)
        return reports[0]

    def reports(self, limit: int = 20) -> list[ReconciliationReport]:
        if not 0 < limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        return self._reports("", {"limit": limit})

    def _reports(self, where: str, parameters: dict[str, Any]) -> list[ReconciliationReport]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT r.run_id, p.correlation_id, r.repair, r.finding_count, "
                    "r.repaired_count, r.findings, r.created_at FROM reconciliation_reports r "
                    f"JOIN pipeline_runs p USING (run_id) {where} "
                    "ORDER BY r.created_at DESC, r.run_id LIMIT :limit"
                ),
                parameters,
            ).mappings()
            return [ReconciliationReport.model_validate(dict(row)) for row in rows]

    def _settle(self, item: _Repair, repair: bool) -> Finding:
        finding = item.finding
        record_finding(finding.kind)
        if not (repair and finding.repairable and item.action):
            return finding
        try:
            item.action()
        except Exception as error:
            if is_transient(error):
                raise
            record_repair(finding.kind, False)
            logger.warning(
                "reconciliation_repair_failed", kind=finding.kind, error_type=type(error).__name__
            )
            return finding.model_copy(update={"repair_error": persistable_message("repair", error)})
        record_repair(finding.kind, True)
        return finding.model_copy(update={"repaired": True})

    def _check(self, check: Check, threshold: int, retention: int, run: UUID) -> Iterator[_Repair]:
        match check:
            case "runs":
                yield from self._abandoned_runs(threshold, run)
            case "objects":
                yield from self._objects()
            case "lexical":
                yield from self._lexical()
            case "vectors":
                yield from self._vectors()
            case "garbage":
                yield from self._garbage(retention)

    # Runs ---------------------------------------------------------------------------------

    def _abandoned_runs(self, threshold: int, current: UUID) -> Iterator[_Repair]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT run_id, stage, document_id, started_at FROM pipeline_runs "
                    "WHERE status = 'running' AND run_id <> :current "
                    "AND started_at < now() - make_interval(secs => :seconds) "
                    "ORDER BY started_at, run_id"
                ),
                {"current": current, "seconds": threshold},
            ).all()
        for run, stage, document, started_at in rows:
            finding = Finding(
                kind="abandoned_run",
                subject_type="run",
                subject_id=str(run),
                document_id=document,
                detail=f"{stage or 'unknown'} run running since {started_at.isoformat()}",
                repairable=True,
            )
            yield _Repair(finding, partial(self._abandon, run, stage))

    def _abandon(self, run: UUID, stage: str | None) -> None:
        parameters = {"run": run, "message": ABANDONED_MESSAGE}
        with self.engine.begin() as connection:
            # A run that finished meanwhile keeps its real outcome.
            if not connection.scalar(
                text("SELECT 1 FROM pipeline_runs WHERE run_id = :run AND status = 'running'"),
                parameters,
            ):
                return
            connection.execute(
                text(
                    "UPDATE stage_attempts SET status = 'failed', finished_at = now(), "
                    "outcome = 'failed', error_type = 'AbandonedRun', error_message = :message "
                    "WHERE run_id = :run AND status = 'running'"
                ),
                parameters,
            )
            # A run abandoned before its first attempt still appears among failures.
            connection.execute(
                text(
                    "INSERT INTO stage_attempts (attempt_id, run_id, stage, attempt_number, "
                    "status, finished_at, outcome, error_type, error_message) "
                    "SELECT :attempt, :run, :stage, 1, 'failed', now(), 'failed', "
                    "'AbandonedRun', :message "
                    "WHERE NOT EXISTS (SELECT 1 FROM stage_attempts WHERE run_id = :run)"
                ),
                {**parameters, "attempt": uuid4(), "stage": stage or "unknown"},
            )
            connection.execute(
                text(
                    "UPDATE pipeline_runs SET status = 'failed', finished_at = now() "
                    "WHERE run_id = :run AND status = 'running'"
                ),
                parameters,
            )
        record_abandoned(stage or "unknown")

    # Objects ------------------------------------------------------------------------------

    def _objects(self) -> Iterator[_Repair]:
        with self.engine.connect() as connection:
            versions = connection.execute(
                text(
                    "SELECT v.version_id, v.document_id, v.storage_uri, v.size_bytes, d.source, "
                    "d.source_uri FROM document_versions v JOIN documents d USING (document_id) "
                    "ORDER BY v.document_id, v.version_id"
                )
            ).all()
            artifacts = connection.execute(
                text(
                    "SELECT normalization_id, document_id, storage_uri, artifact_bytes "
                    "FROM normalized_documents ORDER BY document_id, normalization_id"
                )
            ).all()
        recorded = {row.storage_uri for row in versions} | {row.storage_uri for row in artifacts}
        buckets = {split_uri(uri)[0] for uri in recorded}
        buckets |= {self.settings.bronze_bucket, self.settings.silver_bucket}
        listed = {uri: size for bucket in sorted(buckets) for uri, size in self._listing(bucket)}
        # Bronze first: regenerating Silver reads Bronze.
        for version in versions:
            kind = _object_state(listed, version.storage_uri, version.size_bytes)
            if kind is None:
                continue
            source = readable_source(version.source, version.source_uri)
            yield _Repair(
                Finding(
                    kind=kind,
                    subject_type="document_version",
                    subject_id=str(version.version_id),
                    document_id=version.document_id,
                    detail=f"Bronze object {version.storage_uri}"
                    + ("" if source else "; no readable source to restore it from"),
                    repairable=source is not None,
                ),
                partial(self.services.ingestion.restore_object, version.version_id),
            )
        for artifact in artifacts:
            kind = _object_state(listed, artifact.storage_uri, artifact.artifact_bytes)
            if kind is None:
                continue
            yield _Repair(
                Finding(
                    kind=kind,
                    subject_type="normalized_document",
                    subject_id=str(artifact.normalization_id),
                    document_id=artifact.document_id,
                    detail=f"Silver artifact {artifact.storage_uri}",
                    repairable=True,
                ),
                partial(self.services.normalization.restore_artifact, artifact.normalization_id),
            )
        for uri in sorted(set(listed) - recorded):
            yield _Repair(
                Finding(
                    kind="orphan_object",
                    subject_type="object",
                    subject_id=uri,
                    detail="no metadata references this object; ingestion reuses it if it "
                    "matches, so it is left in place",
                    repairable=False,
                ),
                None,
            )

    def _listing(self, bucket: str) -> Iterator[tuple[str, int]]:
        objects = self.services.ingestion.objects
        with observe_object("bucket_exists", bucket):
            exists = objects.bucket_exists(bucket)
        if not exists:
            return
        # Listed inside the span, then yielded: a span must not stay open across yields.
        with observe_object("list", bucket) as call:
            listed = [
                (f"s3://{bucket}/{item.object_name}", int(item.size or 0))
                for item in objects.list_objects(bucket, recursive=True)
                if item.object_name is not None and not item.is_dir
            ]
            call.span.set_attribute("ragforge.objects", len(listed))
        yield from listed

    # Lexical index ------------------------------------------------------------------------

    def _lexical(self) -> Iterator[_Repair]:
        analyzer = self.services.lexical.analyzer.analyzer_version
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT i.chunk_set_id, i.analyzer, s.document_id, d.lifecycle_state, "
                    "count(DISTINCT c.text_sha256) AS missing FROM lexical_index_sets i "
                    "JOIN chunk_sets s ON s.chunk_set_id = i.chunk_set_id "
                    "JOIN documents d ON d.document_id = s.document_id "
                    "JOIN chunks c ON c.chunk_set_id = i.chunk_set_id "
                    "WHERE NOT EXISTS (SELECT 1 FROM lexical_texts t "
                    "WHERE t.analyzer = i.analyzer AND t.text_sha256 = c.text_sha256) "
                    "GROUP BY i.chunk_set_id, i.analyzer, s.document_id, d.lifecycle_state "
                    "ORDER BY i.chunk_set_id"
                )
            ).all()
        for chunk_set, set_analyzer, document, state, missing in rows:
            repairable = set_analyzer == analyzer and state == "active"
            yield _Repair(
                Finding(
                    kind="missing_lexical_texts",
                    subject_type="chunk_set",
                    subject_id=str(chunk_set),
                    document_id=document,
                    count=missing,
                    detail=f"{missing} chunk texts lack postings under {set_analyzer}",
                    repairable=repairable,
                ),
                partial(self._reindex_lexical, chunk_set, set_analyzer),
            )

    def _reindex_lexical(self, chunk_set: UUID, analyzer: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(
                text(
                    "DELETE FROM lexical_index_sets "
                    "WHERE chunk_set_id = :id AND analyzer = :analyzer"
                ),
                {"id": chunk_set, "analyzer": analyzer},
            )
        self.services.lexical.index(chunk_set)

    # Vector index -------------------------------------------------------------------------

    def _vectors(self) -> Iterator[_Repair]:
        indexing = self.services.indexing
        with self.engine.connect() as connection:
            embedding_models = connection.execute(
                text("SELECT model_id, model FROM embedding_models ORDER BY model, model_id")
            ).all()
        known: set[str] = set()
        for model_id, model in embedding_models:
            collection = indexing.collection(model, model_id)
            known.add(collection)
            yield from self._collection(collection, model_id)
        prefix = f"{self.settings.qdrant_collection_prefix}_"
        with observe_vector("get_collections", prefix.rstrip("_")):
            listed = indexing.client.get_collections().collections
        for existing in sorted(c.name for c in listed):
            if existing.startswith(prefix) and existing not in known:
                yield _Repair(
                    Finding(
                        kind="unknown_collection",
                        subject_type="collection",
                        subject_id=existing,
                        detail="no embedding model in PostgreSQL maps to this collection",
                        repairable=False,
                    ),
                    None,
                )

    def _collection(self, collection: str, model_id: UUID) -> Iterator[_Repair]:
        indexing = self.services.indexing
        with self.engine.connect() as connection:
            expected = {
                row.chunk_set_id: row
                for row in connection.execute(
                    text(
                        "SELECT e.embedding_set_id, e.chunk_set_id, e.document_id "
                        "FROM embedding_sets e JOIN documents d ON d.document_id = e.document_id "
                        "WHERE e.model_id = :model AND d.lifecycle_state = 'active' "
                        "AND d.current_version_id = e.version_id AND EXISTS ("
                        "SELECT 1 FROM lineage_edges l WHERE l.parent_type = 'embedding_set' "
                        "AND l.parent_id = CAST(e.embedding_set_id AS text) "
                        "AND l.child_type = 'vector_collection' AND l.child_id = :collection) "
                        "ORDER BY e.chunk_set_id"
                    ),
                    {"model": model_id, "collection": collection},
                )
            }
        with observe_vector("collection_exists", collection):
            exists = indexing.client.collection_exists(collection)
        if not exists:
            for row in expected.values():
                yield self._reindex(
                    "missing_collection",
                    row,
                    1,
                    f"collection {collection} is missing; it held this embedding set",
                )
            return
        observed = self._points(collection)
        with self.engine.connect() as connection:
            chunk_sets = {
                row.chunk_set_id: row
                for row in connection.execute(
                    text(
                        "SELECT s.chunk_set_id, s.document_id, (d.lifecycle_state = 'active' "
                        "AND d.current_version_id = s.version_id) AS current FROM chunk_sets s "
                        "JOIN documents d ON d.document_id = s.document_id "
                        "WHERE s.chunk_set_id = ANY(CAST(:ids AS uuid[]))"
                    ),
                    {"ids": [key for key in observed if isinstance(key, UUID)]},
                )
            }
            for chunk_set, row in expected.items():
                chunks = {
                    str(chunk_id): sha
                    for chunk_id, sha in connection.execute(
                        text("SELECT chunk_id, text_sha256 FROM chunks WHERE chunk_set_id = :id"),
                        {"id": chunk_set},
                    )
                }
                actual = observed.pop(chunk_set, {})
                missing = len(chunks.keys() - actual.keys())
                mismatched = sum(
                    1 for key in chunks.keys() & actual.keys() if chunks[key] != actual[key]
                )
                if missing:
                    yield self._reindex(
                        "missing_points",
                        row,
                        missing,
                        f"{missing} of {len(chunks)} points are missing from {collection}",
                    )
                elif mismatched:
                    yield self._reindex(
                        "mismatched_points",
                        row,
                        mismatched,
                        f"{mismatched} points in {collection} do not match their chunk text",
                    )
                if unexpected := sorted(actual.keys() - chunks.keys()):
                    yield self._delete(
                        "unexpected_points",
                        collection,
                        "chunk_set",
                        str(chunk_set),
                        row.document_id,
                        unexpected,
                        "points claim this chunk set but are none of its chunks",
                    )
        for key, points in sorted(observed.items(), key=lambda item: str(item[0])):
            known = chunk_sets.get(key) if isinstance(key, UUID) else None
            if known is not None and known.current:
                continue  # Current but not yet recorded as indexed: indexing is in flight.
            ids = sorted(points)
            if known is None:
                yield self._delete(
                    "unknown_points",
                    collection,
                    "chunk_set",
                    str(key),
                    None,
                    ids,
                    "PostgreSQL has no such chunk set",
                )
            else:
                yield self._delete(
                    "stale_points",
                    collection,
                    "chunk_set",
                    str(key),
                    known.document_id,
                    ids,
                    "the chunk set belongs to a deleted document or a superseded version",
                    purge=(cast(UUID, key), model_id),
                )

    def _points(self, collection: str) -> dict[UUID | str, dict[str, str | None]]:
        """Point IDs and text digests, grouped by the chunk set their payload names."""

        grouped: dict[UUID | str, dict[str, str | None]] = defaultdict(dict)
        offset: Any = None
        while True:
            with observe_vector("scroll", collection) as current:
                points, offset = self.services.indexing.client.scroll(
                    collection,
                    limit=SCROLL_PAGE,
                    offset=offset,
                    with_payload=models.PayloadSelectorInclude(
                        include=["chunk_set_id", "text_sha256"]
                    ),
                    with_vectors=False,
                )
                current.set_attribute("ragforge.points", len(points))
            for point in points:
                payload = point.payload or {}
                grouped[_chunk_set_key(payload.get("chunk_set_id"))][str(point.id)] = payload.get(
                    "text_sha256"
                )
            if offset is None:
                return grouped

    def _reindex(self, kind: FindingKind, row: Any, count: int, detail: str) -> _Repair:
        return _Repair(
            Finding(
                kind=kind,
                subject_type="embedding_set",
                subject_id=str(row.embedding_set_id),
                document_id=row.document_id,
                count=count,
                detail=detail,
                repairable=True,
            ),
            partial(self.services.indexing.index, row.embedding_set_id, force=True),
        )

    def _delete(
        self,
        kind: FindingKind,
        collection: str,
        subject_type: str,
        subject_id: str,
        document: UUID | None,
        ids: list[str],
        detail: str,
        purge: tuple[UUID, UUID] | None = None,
    ) -> _Repair:
        def action() -> None:
            for start in range(0, len(ids), DELETE_BATCH):
                batch = ids[start : start + DELETE_BATCH]
                with observe_vector("delete", collection) as current:
                    current.set_attribute("ragforge.points", len(batch))
                    self.services.indexing.client.delete(
                        collection,
                        points_selector=models.PointIdsList(points=cast(list[Any], batch)),
                        wait=True,
                    )
            if purge is not None:
                with self.engine.begin() as connection:
                    _forget_indexed(connection, collection, *purge)

        return _Repair(
            Finding(
                kind=kind,
                subject_type=subject_type,
                subject_id=subject_id,
                document_id=document,
                count=len(ids),
                detail=f"{len(ids)} points in {collection}: {detail}",
                repairable=True,
            ),
            action,
        )

    # Garbage ------------------------------------------------------------------------------

    def _garbage(self, retention: int) -> Iterator[_Repair]:
        collector = GarbageCollector(self.engine, retention)
        for embedding_set in collector.inactive_embedding_sets():
            yield _Repair(
                Finding(
                    kind="inactive_embedding_set",
                    subject_type="embedding_set",
                    subject_id=str(embedding_set.embedding_set_id),
                    document_id=embedding_set.document_id,
                    detail=f"{embedding_set.vector_count} vectors under {embedding_set.model}; "
                    + _inactive(embedding_set.document_deleted, embedding_set.idle_since),
                    repairable=True,
                ),
                partial(collector.collect_embedding_set, embedding_set.embedding_set_id),
            )
        for index_set in collector.inactive_lexical_index_sets():
            yield _Repair(
                Finding(
                    kind="inactive_lexical_index_set",
                    subject_type="chunk_set",
                    subject_id=str(index_set.chunk_set_id),
                    document_id=index_set.document_id,
                    detail=f"{index_set.chunk_count} chunks under {index_set.analyzer}; "
                    + _inactive(index_set.document_deleted, index_set.idle_since),
                    repairable=True,
                ),
                partial(
                    collector.collect_lexical_index_set, index_set.chunk_set_id, index_set.analyzer
                ),
            )
        # Counted after a repair pass collected the sets above, so their rows are included.
        for vectors in collector.unreferenced_vectors():
            yield _Repair(
                Finding(
                    kind="unreferenced_vectors",
                    subject_type="embedding_model",
                    subject_id=str(vectors.model_id),
                    count=vectors.count,
                    detail=f"{vectors.count} vectors under {vectors.model} are used by no "
                    "retained embedding set",
                    repairable=True,
                ),
                partial(collector.sweep_vectors, vectors.model_id),
            )
        for texts in collector.unreferenced_texts():
            yield _Repair(
                Finding(
                    kind="unreferenced_lexical_texts",
                    subject_type="analyzer",
                    subject_id=texts.analyzer,
                    count=texts.count,
                    detail=f"{texts.count} chunk texts and their postings under {texts.analyzer} "
                    "are used by no retained lexical index set",
                    repairable=True,
                ),
                partial(collector.sweep_texts, texts.analyzer),
            )


def _inactive(document_deleted: bool, idle_since: datetime) -> str:
    owner = "a deleted document" if document_deleted else "a superseded version"
    return f"the set belongs to {owner} and is unchanged since {idle_since.isoformat()}"


def _object_state(
    listed: dict[str, int], uri: str, size: int | None
) -> Literal["missing_object", "damaged_object"] | None:
    if uri not in listed:
        return "missing_object"
    if size is not None and listed[uri] != size:
        return "damaged_object"
    return None


def _chunk_set_key(value: object) -> UUID | str:
    try:
        return UUID(str(value))
    except ValueError:
        return f"payload:{value}"


def _forget_indexed(connection: Connection, collection: str, chunk_set: UUID, model: UUID) -> None:
    """Purged points no longer count as indexed, so a version made current again is
    re-indexed by the pipeline instead of being skipped by the indexing checkpoint."""

    connection.execute(
        text(
            "DELETE FROM lineage_edges l USING embedding_sets e "
            "WHERE e.chunk_set_id = :chunk_set AND e.model_id = :model "
            "AND l.parent_type = 'embedding_set' "
            "AND l.parent_id = CAST(e.embedding_set_id AS text) "
            "AND l.child_type = 'vector_collection' AND l.child_id = :collection"
        ),
        {"chunk_set": chunk_set, "model": model, "collection": collection},
    )
