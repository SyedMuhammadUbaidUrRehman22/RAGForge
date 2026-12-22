"""The scripted demonstration: change, skip, migrate, break, recover, and prove it.

Each phase works through the services, commands, and worker processes a deployment uses,
measures what happened from PostgreSQL and Qdrant, and checks the claim it demonstrates.
A check that fails fails the showcase, which makes it an end-to-end test as well.
"""

import hashlib
import os
import platform
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any
from uuid import UUID

import orjson
from pydantic import BaseModel, Field
from qdrant_client import models as qdrant_models
from sqlalchemy import text

from ragforge.config import Settings
from ragforge.demo import corpus
from ragforge.demo.faulty_worker import HANGING
from ragforge.demo.load import LoadReport, read_questions, run_load
from ragforge.demo.sandbox import Processes, Sandbox, broker_reachable, wait_until
from ragforge.domain.contracts import MigrationReport
from ragforge.domain.errors import ConflictError
from ragforge.evaluation.retrieval import Dataset, load_dataset
from ragforge.events.dead_letters import DeadLetterFilter, DeadLetterQueue
from ragforge.ingestion.service import canonical_file
from ragforge.orchestration.lineage import Lineage, LineageService
from ragforge.orchestration.model_migration import ModelMigrations, format_report
from ragforge.orchestration.pipeline import STAGES, DocumentPipeline, Services
from ragforge.orchestration.reconciliation import Reconciler
from ragforge.retrieval.service import RetrievalRequest, RetrievalResult, RetrievalService
from ragforge.storage.objects import split_uri

INCUMBENT, CANDIDATE = "hashing@1", "subword-hashing@1"
CHANGED_SHARE = 0.02
MIN_CHANGED = 4
TRACED_HITS = 10
OTHER_STAGES = ("normalization", "chunking", "lexical_indexing", "indexing")


class Check(BaseModel):
    claim: str
    ok: bool
    evidence: str


class Event(BaseModel):
    seconds: float
    phase: str
    message: str


class Counts(BaseModel):
    """The deployment's contents at one moment."""

    moment: str
    documents: int
    versions: int
    chunks: int
    vectors: int
    runs_succeeded: int
    runs_failed: int
    points: dict[str, int] = Field(description="Points in each model's collection")


class IngestPhase(BaseModel):
    """One pass of every stage over a list of files."""

    documents: int
    changed: int
    unchanged: int
    stages_run: int
    stages_skipped: int = Field(description="Finished before, so not run again")
    vectors_generated: int
    vectors_reused: int = Field(description="Chunks whose text already had a vector")
    size_bytes: int
    load: LoadReport


class MigrationPhase(BaseModel):
    report: MigrationReport
    vectors_generated: int
    build_seconds: float
    vectors_per_second: float
    incumbent_digest_before: str
    incumbent_digest_after: str
    refused_without_report: str
    rolled_back_to: str
    second_migration_vectors_generated: int
    serving_model: str
    queries: dict[str, LoadReport] = Field(description="The same queries, by serving model")
    hits_traced: int
    example: Lineage


class RecoveryPhase(BaseModel):
    changed: int
    killed_process: int
    retries: int
    dead_letters: int
    replayed: int
    seconds: float
    exit_codes: dict[str, int]
    finished_embeddings: int = Field(description="Successful embedding runs of the changed files")


class ReconciliationPhase(BaseModel):
    damage: list[str]
    found: dict[str, int]
    repaired: int
    left: int = Field(description="Findings of the pass after the repair")


class ShowcaseReport(BaseModel):
    started_at: datetime
    seconds: float
    machine: str
    seed: int
    documents: int
    concurrency: int
    corpus_sha256: str = Field(description="Of the generated corpus, before any revision")
    ingest: IngestPhase
    change: IngestPhase
    migration: MigrationPhase
    recovery: RecoveryPhase | None = None
    recovery_skipped: str | None = None
    reconciliation: ReconciliationPhase
    counts: list[Counts]
    timeline: list[Event]
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.ok for check in self.checks)


class _Processed(BaseModel):
    document_id: UUID
    changed: bool
    run: int
    skipped: int


class Showcase:
    """One demonstration in a sandbox that exists already."""

    def __init__(
        self,
        sandbox: Sandbox,
        output: Path,
        *,
        documents: int = 200,
        seed: int = 7,
        concurrency: int = 4,
        queries: int = 200,
        streaming: bool = True,
        say: Callable[[str], None] = lambda line: None,
    ) -> None:
        self.sandbox = sandbox
        self.settings = sandbox.settings
        self.output = output
        self.root = output / "corpus"
        self.documents = documents
        self.seed = seed
        self.concurrency = concurrency
        self.queries = queries
        self.streaming = streaming
        self.share = max(CHANGED_SHARE, min(1.0, MIN_CHANGED / documents))
        self.say = say
        self.phase = "start"
        self.started = time.perf_counter()
        self.timeline: list[Event] = []
        self.checks: list[Check] = []
        self.counts: list[Counts] = []
        self.services = Services.from_settings(self.settings)
        self.retrieval = RetrievalService(
            self.services.engine, self.services.indexing.client, self.settings
        )
        self.migrations = ModelMigrations(self.services, self.retrieval)
        self.lineage = LineageService(self.services)

    def close(self) -> None:
        self.services.close()

    def run(self) -> ShowcaseReport:
        started_at = datetime.now(UTC)
        with self._phase("ingest"):
            manifest = corpus.generate(self.root, self.documents, self.seed)
            self._note(
                f"generated {manifest.documents} documents, corpus {manifest.corpus_sha256[:12]}"
            )
            ingest = self._ingest("ingest", corpus.document_paths(self.root))
            self._count("after the first ingest")
            self._check(
                "Every document is searchable",
                self._pending() == 0 and ingest.load.failed == 0,
                f"{ingest.load.succeeded} of {ingest.documents} processed, "
                f"{self._pending()} without a complete index",
            )
        with self._phase("change"):
            change = self._change()
            self._count(f"after {change.changed} changed")
        with self._phase("migrate"):
            migration = self._migrate()
            self._count("after the model migration")
        recovery, skipped = None, self._cannot_stream()
        with self._phase("recover"):
            if skipped is None:
                recovery = self._recover()
                self._count("after the outage")
            else:
                self._note(f"skipped: {skipped}")
        with self._phase("reconcile"):
            reconciliation = self._reconcile(recovery is not None)
            self._count("after reconciliation")
        return ShowcaseReport(
            started_at=started_at,
            seconds=time.perf_counter() - self.started,
            machine=f"{platform.system()} {platform.machine()}, {os.cpu_count()} logical CPUs, "
            f"Python {platform.python_version()}",
            seed=self.seed,
            documents=self.documents,
            concurrency=self.concurrency,
            corpus_sha256=manifest.corpus_sha256,
            ingest=ingest,
            change=change,
            migration=migration,
            recovery=recovery,
            recovery_skipped=skipped,
            reconciliation=reconciliation,
            counts=self.counts,
            timeline=self.timeline,
            checks=self.checks,
        )

    # Phases ---------------------------------------------------------------------------------

    def _ingest(self, name: str, paths: Sequence[Path]) -> IngestPhase:
        pipeline = DocumentPipeline(self.services)
        before = self._embedded()

        def process(path: Path) -> _Processed:
            ingested = self.services.ingestion.ingest_file(path)
            reports = pipeline.run(ingested.document_id, STAGES[1:])
            return _Processed(
                document_id=ingested.document_id,
                changed=ingested.outcome == "created",
                run=1 + sum(report.run_id is not None for report in reports),
                skipped=sum(report.run_id is None for report in reports),
            )

        load, done = run_load(name, [partial(process, path) for path in paths], self.concurrency)
        after = self._embedded()
        phase = IngestPhase(
            documents=len(paths),
            changed=sum(item.changed for item in done),
            unchanged=sum(not item.changed for item in done),
            stages_run=sum(item.run for item in done),
            stages_skipped=sum(item.skipped for item in done),
            vectors_generated=after[0] - before[0],
            vectors_reused=after[1] - before[1],
            size_bytes=sum(path.stat().st_size for path in paths),
            load=load,
        )
        self._note(
            f"{phase.changed} changed and {phase.unchanged} unchanged in {load.seconds:.1f} s "
            f"({load.per_second:.1f} documents/s); {phase.stages_run} stages run, "
            f"{phase.stages_skipped} skipped; {phase.vectors_generated} vectors generated, "
            f"{phase.vectors_reused} reused"
        )
        return phase

    def _change(self) -> IngestPhase:
        changed = corpus.revise(self.root, self.share)
        self._note(f"revised {len(changed)} of {self.documents} documents")
        phase = self._ingest("change", corpus.document_paths(self.root))
        self._check(
            "Only changed documents are processed again",
            (phase.changed, phase.unchanged) == (len(changed), self.documents - len(changed))
            and phase.stages_run == self.documents + 5 * len(changed)
            and self._pending() == 0,
            f"{phase.unchanged} unchanged were skipped after comparing their digest, "
            f"{phase.changed} changed ran all stages",
        )
        self._check(
            "Only changed text is embedded again",
            phase.vectors_generated <= 2 * len(changed) and phase.vectors_reused > 0,
            f"{phase.vectors_generated} vectors generated and {phase.vectors_reused} reused "
            f"in {phase.changed} documents",
        )
        return phase

    def _migrate(self) -> MigrationPhase:
        dataset = load_dataset(self.root / corpus.QUESTIONS, self.root)
        queries = {INCUMBENT: self._query(INCUMBENT)}
        digest = self._collection_digest(INCUMBENT)
        migration = self.migrations.start(CANDIDATE, note="showcase").migration_id
        built = self.migrations.build(migration)
        self._note(
            f"{CANDIDATE}: {built.built} documents, {built.vectors_generated} vectors in "
            f"{built.seconds:.1f} s, in a collection of its own"
        )
        refused = "it was promoted"
        try:
            self.migrations.promote(migration)
        except ConflictError as error:
            refused = str(error)
        self._check(
            "A promotion needs a stored evaluation report",
            refused != "it was promoted",
            f"refused: {refused}",
        )
        report = self._evaluate(migration, dataset)
        self.migrations.promote(migration, note="the report passed")
        self._note(f"promoted {CANDIDATE}")
        queries[CANDIDATE] = self._query(CANDIDATE)
        example, traced = self._trace(dataset)
        after = self._collection_digest(INCUMBENT)
        self._check(
            "The migration did not touch the incumbent's index",
            after == digest,
            f"vectors and payloads of {INCUMBENT} hash to {digest[:12]} before and "
            f"{after[:12]} after",
        )
        rolled_back = self.migrations.rollback(migration, "showing the way back").serving_model
        answered = self._answer(dataset.examples[0].question).model
        self._note(f"rolled back; {answered} answers queries again")
        self._check(
            "A promotion can be rolled back",
            (rolled_back, answered) == (INCUMBENT, INCUMBENT),
            f"queries were answered with {answered} right after the rollback",
        )
        second = self.migrations.start(CANDIDATE, note="after the rollback").migration_id
        rebuilt = self.migrations.build(second)
        self._evaluate(second, dataset)
        serving = self.migrations.promote(second, note="for good").serving_model
        self._note(f"promoted {serving} again")
        self._check(
            "A repeated migration embeds nothing again",
            rebuilt.vectors_generated == 0 and serving == CANDIDATE,
            f"{rebuilt.vectors_generated} vectors generated, {serving} serves",
        )
        return MigrationPhase(
            report=report,
            vectors_generated=built.vectors_generated,
            build_seconds=built.seconds,
            vectors_per_second=built.vectors_generated / built.seconds,
            incumbent_digest_before=digest,
            incumbent_digest_after=after,
            refused_without_report=refused,
            rolled_back_to=rolled_back,
            second_migration_vectors_generated=rebuilt.vectors_generated,
            serving_model=serving,
            queries=queries,
            hits_traced=traced,
            example=example,
        )

    def _recover(self) -> RecoveryPhase:
        """Real processes on a real broker: one dies, one fails, and a third one recovers."""

        settings = self.settings.model_copy(
            update={
                "log_level": "INFO",  # the workers' logs are part of the evidence
                "events_enabled": True,
                "events_partitions": 2,
                "events_max_attempts": 3,
                "events_retry_backoff_seconds": 0.2,
                "embedding_max_attempts": 2,
                "retry_backoff_seconds": 0.1,
            }
        )
        self.sandbox.used_topics = True
        started = time.perf_counter()
        queue = DeadLetterQueue(self.services.engine)
        paths = corpus.revise(self.root, self.share)
        others = [option for stage in OTHER_STAGES for option in ("--stage", stage)]
        codes: dict[str, int] = {}
        with Processes(settings, self.output / "logs") as processes:
            processes.start("relay", "ragforge.cli", "events", "relay")
            processes.start("other-stages", "ragforge.cli", "events", "work", *others)
            victim = processes.start("embedding-1-killed", "ragforge.demo.faulty_worker", "hang")
            documents = self._announce(settings, paths)
            self._note(f"changed {len(documents)} documents; events carry them from here")
            wait_until(
                lambda: HANGING in processes.log("embedding-1-killed"),
                "the embedding worker to start a document",
                processes,
            )
            processes.kill("embedding-1-killed")
            self._note(f"killed embedding worker {victim} in the middle of a document")
            processes.start("embedding-2-refused", "ragforge.demo.faulty_worker", "refuse")
            self._note("a new worker takes over, but its model server refuses connections")
            wait_until(
                lambda: queue.status().open_dead_letters >= len(documents),
                "the retries to be used up",
                processes,
            )
            letters = queue.list(DeadLetterFilter(consumer="embedding"), "open", 500)
            retries = self._scalar(
                "SELECT count(*) FROM event_outbox WHERE attempt > 1 AND topic LIKE '%embedding%'"
            )
            self._note(f"{retries} retries later, {len(letters)} events are dead letters")
            codes["embedding-2-refused"] = processes.stop("embedding-2-refused")
            processes.start(
                "embedding-3-healthy", "ragforge.cli", "events", "work", "--stage", "embedding"
            )
            replayed = len(
                queue.replay_matching(
                    DeadLetterFilter(consumer="embedding"), 500, "the model server is back"
                )
            )
            self._note(f"the model server is back; replayed {replayed} dead letters")
            wait_until(
                lambda: self._pending() == 0 and self._unfinished_events() == 0,
                "the replayed documents to be searchable",
                processes,
            )
            for name in list(processes.running):
                codes[name] = processes.stop(name)
        seconds = time.perf_counter() - started
        finished = self._scalar(
            "SELECT count(*) FROM pipeline_runs r "
            "JOIN chunk_sets c ON CAST(c.chunk_set_id AS text) = r.input_id "
            "JOIN documents d ON d.current_version_id = c.version_id "
            "WHERE r.stage = 'embedding' AND r.status = 'succeeded' "
            "AND d.document_id = ANY(:documents)",
            documents=documents,
        )
        self._note(f"every document is searchable again after {seconds:.1f} s")
        self._check(
            "Transient failures are retried, then kept as dead letters",
            retries == 2 * len(documents) and len(letters) == len(documents),
            f"{retries} retries and {len(letters)} dead letters for {len(documents)} documents, "
            f"all {', '.join(sorted({letter.error_type for letter in letters}))}",
        )
        self._check(
            "Recovery loses and repeats nothing",
            finished == len(documents) == replayed and self._pending() == 0,
            f"{replayed} replayed, {finished} documents embedded exactly once each, "
            f"{self._pending()} missing",
        )
        self._check(
            "Workers stop cleanly when asked",
            set(codes.values()) == {0},
            ", ".join(f"{name}: {code}" for name, code in sorted(codes.items())),
        )
        return RecoveryPhase(
            changed=len(documents),
            killed_process=victim,
            retries=retries,
            dead_letters=len(letters),
            replayed=replayed,
            seconds=seconds,
            exit_codes=codes,
            finished_embeddings=finished,
        )

    def _reconcile(self, killed: bool) -> ReconciliationPhase:
        damage = self._damage()
        if killed:
            damage.append("left the run of the killed worker unfinished")
        for item in damage:
            self._note(item)
        reconciler = Reconciler(self.services, self.settings)
        # Every worker has stopped, so a run that is still `running` can only be the killed one.
        first = reconciler.reconcile(repair=True, abandoned_after_seconds=0)
        found: dict[str, int] = {}
        for finding in first.findings:
            found[finding.kind] = found.get(finding.kind, 0) + 1
        self._note(
            f"reconciliation repaired {first.repaired_count} of {first.finding_count} findings: "
            + ", ".join(f"{kind} {count}" for kind, count in sorted(found.items()))
        )
        second = reconciler.reconcile(repair=False, abandoned_after_seconds=0)
        self._note(f"the next pass found {second.finding_count}")
        expected = {"missing_points", "missing_object"} | ({"abandoned_run"} if killed else set())
        self._check(
            "Reconciliation finds and repairs the damage",
            expected <= found.keys() and first.repaired_count == first.finding_count,
            f"found {', '.join(sorted(found))}; repaired {first.repaired_count}",
        )
        self._check("The next pass finds nothing", second.clean, f"{second.finding_count} findings")
        points, chunks = self._points(CANDIDATE), self._searchable_chunks()
        self._check(
            "The index holds exactly the current chunks",
            points == chunks,
            f"{points} points for {chunks} chunks",
        )
        return ReconciliationPhase(
            damage=damage,
            found=found,
            repaired=first.repaired_count,
            left=second.finding_count,
        )

    # Steps ----------------------------------------------------------------------------------

    def _announce(self, settings: Settings, paths: Sequence[Path]) -> list[UUID]:
        """Ingest with events on: the outbox hands the documents to the workers."""

        services = Services.from_settings(settings)
        try:
            return [services.ingestion.ingest_file(path).document_id for path in paths]
        finally:
            services.close()

    def _evaluate(self, migration: UUID, dataset: Dataset) -> MigrationReport:
        report = self.migrations.evaluate(migration, dataset)
        for line in format_report(report).splitlines():
            self._note(line)
        self._check(
            "The candidate is at least as good as the incumbent",
            report.passed,
            f"{report.query_count} questions, no configuration loses more than "
            f"{report.max_regression:g}"
            if report.passed
            else "; ".join(report.failures),
        )
        return report

    def _query(self, model: str) -> LoadReport:
        questions = read_questions(self.root / corpus.QUESTIONS)
        requests = [
            partial(self._answer, questions[number % len(questions)])
            for number in range(self.queries)
        ]
        load, results = run_load(f"queries with {model}", requests, self.concurrency)
        assert load.latency_ms is not None or load.failed
        self._check(
            f"{model} answers every query",
            load.failed == 0 and {result.model for result in results} == {model},
            f"{load.succeeded} of {load.requests}, {load.per_second:.1f}/s"
            + (f", p95 {load.latency_ms.p95:.0f} ms" if load.latency_ms else ""),
        )
        return load

    def _answer(self, question: str) -> RetrievalResult:
        return self.retrieval.retrieve(RetrievalRequest(query=question))

    def _trace(self, dataset: Dataset) -> tuple[Lineage, int]:
        """Prove the best hit of several questions back to the file on disk."""

        example: Lineage | None = None
        proven = traced = 0
        for question in dataset.examples[:TRACED_HITS]:
            run = self._answer(question.question).retrieval_run_id
            assert run is not None
            lineage = self.lineage.trace_hit(run, verify=True)
            traced += 1
            proven += lineage.verified and self._names_a_file(lineage)
            example = example or lineage
        assert example is not None
        self._check(
            "A hit is traced to its original bytes",
            proven == traced,
            f"{proven} of {traced} best hits proven at every step, down to the source file",
        )
        return example, traced

    def _names_a_file(self, lineage: Lineage) -> bool:
        """Whether a source file has the digest the hit was traced to."""

        files = corpus.load_manifest(self.root).files
        return any(
            file.sha256 == lineage.bronze.content_sha256
            and canonical_file(self.root / path).as_uri() == lineage.source.source_uri
            for path, file in files.items()
        )

    def _damage(self) -> list[str]:
        """Lose a document's points and another one's Silver artifact, as an outage might."""

        with self.services.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT c.chunk_set_id, n.storage_uri FROM chunk_sets c "
                    "JOIN documents d ON d.current_version_id = c.version_id "
                    "JOIN normalized_documents n ON n.normalization_id = c.normalization_id "
                    "ORDER BY c.chunk_set_id LIMIT 2"
                )
            ).all()
        condition = qdrant_models.FieldCondition(
            key="chunk_set_id", match=qdrant_models.MatchValue(value=str(rows[0].chunk_set_id))
        )
        self.services.indexing.client.delete(
            self._collection(CANDIDATE), qdrant_models.Filter(must=[condition]), wait=True
        )
        self.services.ingestion.objects.remove_object(*split_uri(rows[-1].storage_uri))
        return [
            f"deleted the points of chunk set {rows[0].chunk_set_id} from Qdrant",
            f"deleted the Silver artifact {rows[-1].storage_uri.rpartition('/')[2]}",
        ]

    def _cannot_stream(self) -> str | None:
        if not self.streaming:
            return "streaming was switched off"
        if not broker_reachable(self.settings):
            return "no broker answers, or the streaming extra is not installed"
        return None

    # Measurements ---------------------------------------------------------------------------

    def _scalar(self, sql: str, **parameters: Any) -> int:
        with self.services.engine.connect() as connection:
            return int(connection.scalar(text(sql), parameters) or 0)

    def _embedded(self) -> tuple[int, int]:
        """Vectors generated, and chunks that reused one, over all embedding sets."""

        generated = self._scalar("SELECT sum(new_vector_count) FROM embedding_sets")
        return generated, self._scalar("SELECT sum(vector_count) FROM embedding_sets") - generated

    def _pending(self) -> int:
        """Documents the serving model's index does not cover."""

        serving = next(model for model in self.migrations.models() if model.serving)
        assert serving.coverage is not None
        return self.documents - serving.coverage.indexed

    def _unfinished_events(self) -> int:
        return self._scalar(
            "SELECT (SELECT count(*) FROM event_outbox WHERE published_at IS NULL) + "
            "(SELECT count(*) FROM event_deliveries WHERE status IN ('processing', 'retrying'))"
        )

    def _searchable_chunks(self) -> int:
        return self._scalar(
            "SELECT count(*) FROM chunks c JOIN documents d ON d.current_version_id = c.version_id"
        )

    def _collection(self, model: str) -> str:
        return next(m.collection for m in self.migrations.models() if m.model == model)

    def _points(self, model: str) -> int:
        client, name = self.services.indexing.client, self._collection(model)
        return client.count(name, exact=True).count if client.collection_exists(name) else 0

    def _collection_digest(self, model: str) -> str:
        """SHA-256 over every point of a model's collection: ID, payload, and vector."""

        digest = hashlib.sha256()
        client, name, offset = self.services.indexing.client, self._collection(model), None
        while True:
            points, offset = client.scroll(
                name, limit=1000, offset=offset, with_payload=True, with_vectors=True
            )
            for point in points:  # scrolling returns them in the order of their IDs
                digest.update(
                    orjson.dumps(
                        [str(point.id), point.payload, point.vector], option=orjson.OPT_SORT_KEYS
                    )
                )
            if offset is None:
                return digest.hexdigest()

    def _count(self, moment: str) -> None:
        with self.services.engine.connect() as connection:
            row = connection.execute(
                text(
                    "SELECT (SELECT count(*) FROM documents) AS documents, "
                    "(SELECT count(*) FROM document_versions) AS versions, "
                    "(SELECT count(*) FROM chunks) AS chunks, "
                    "(SELECT count(*) FROM embedding_vectors) AS vectors, "
                    "count(*) FILTER (WHERE status = 'succeeded') AS runs_succeeded, "
                    "count(*) FILTER (WHERE status = 'failed') AS runs_failed FROM pipeline_runs"
                )
            ).mappings()
            counted = dict(row.one())
        points = {model: self._points(model) for model in (INCUMBENT, CANDIDATE)}
        self.counts.append(Counts(moment=moment, points=points, **counted))

    # Reporting ------------------------------------------------------------------------------

    @contextmanager
    def _phase(self, name: str) -> Iterator[None]:
        self.phase = name
        yield

    def _note(self, message: str) -> None:
        seconds = time.perf_counter() - self.started
        self.timeline.append(Event(seconds=seconds, phase=self.phase, message=message))
        self.say(f"{seconds:7.1f} s  {self.phase:<9}  {message}")

    def _check(self, claim: str, ok: bool, evidence: str) -> None:
        self.checks.append(Check(claim=claim, ok=ok, evidence=evidence))
        self._note(f"{'PASS' if ok else 'FAIL'}  {claim}: {evidence}")
