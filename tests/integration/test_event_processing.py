"""M8 acceptance without a broker: outbox atomicity, idempotent consumers, and dead letters.

`Bus` stands in for the broker. It takes what the relay publishes and hands each message
to every consumer of its topic, in any order and any number of times. `test_streaming.py`
runs the same consumers against a real one.
"""

import random
from collections import Counter
from collections.abc import Iterator, Sequence
from io import BytesIO
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import orjson
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import DBAPIError, OperationalError
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.config import Settings
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError
from ragforge.domain.events import EventType
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.events.consumer import CONSUMERS, Disposition, EventProcessor, Message, topics_of
from ragforge.events.dead_letters import DeadLetterFilter, DeadLetterQueue
from ragforge.events.outbox import OutboxMessage, OutboxRelay
from ragforge.ingestion.service import IngestionResult, IngestionService
from ragforge.observability.state import StateCollector
from ragforge.orchestration.pipeline import DocumentPipeline, Services, Stage
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService

pytestmark = pytest.mark.integration

DOWN = ConnectionError("vector store at 10.0.0.7 refused SECRET-TOKEN")


@pytest.fixture
def settings(indexing: IndexingService) -> Settings:
    return indexing.settings.model_copy(
        update={
            "events_enabled": True,
            "events_retry_backoff_seconds": 0.0,
            "events_max_attempts": 3,
            "indexing_max_attempts": 1,
            "embedding_max_attempts": 1,
            "normalization_max_attempts": 1,
        }
    )


@pytest.fixture
def services(
    ingestion: IngestionService, indexing: IndexingService, settings: Settings
) -> Services:
    engine, objects = ingestion.engine, ingestion.objects
    return Services(
        IngestionService(engine, objects, settings),
        NormalizationService(engine, objects, settings),
        ChunkingService(engine, objects, settings),
        EmbeddingService(engine, settings),
        IndexingService(engine, indexing.client, settings),
        LexicalIndexService(engine, settings),
    )


class Bus:
    def __init__(self, services: Services, settings: Settings) -> None:
        self.processors = {
            consumer: EventProcessor(services, settings, consumer) for consumer in CONSUMERS
        }
        self.queue: list[OutboxMessage] = []
        self.log: list[OutboxMessage] = []
        self.handled: list[tuple[Stage, str, Disposition]] = []
        self.relay = OutboxRelay(services.engine, self.publish)

    def publish(self, messages: Sequence[OutboxMessage]) -> None:
        self.queue.extend(messages)
        self.log.extend(messages)

    def drain(self) -> None:
        while self.relay.drain_once():
            pass

    def deliver(self, message: OutboxMessage) -> list[Disposition]:
        found = []
        for consumer, processor in self.processors.items():
            if message.topic in topics_of(consumer):
                result = processor.process(as_message(message))
                self.handled.append((consumer, message.envelope.event_type, result))
                found.append(result)
        return found

    def run(self, shuffle: random.Random | None = None, copies: int = 1) -> None:
        """Publish and deliver until nothing is left."""

        self.drain()
        while self.queue:
            if shuffle:
                shuffle.shuffle(self.queue)
            message = self.queue.pop(0)
            for _ in range(copies):
                self.deliver(message)
            self.drain()

    def types(self) -> list[str]:
        return [message.envelope.event_type for message in self.log]


def as_message(message: OutboxMessage) -> Message:
    return Message(message.topic, 0, message.outbox_id, message.envelope.dump(), message.attempt)


@pytest.fixture
def bus(services: Services, settings: Settings) -> Bus:
    return Bus(services, settings)


def upload(
    services: Services, body: str, name: str = "notes.md", correlation: UUID | None = None
) -> IngestionResult:
    return services.ingestion.ingest(
        BytesIO(body.encode()), "upload", f"upload://local/{name}", name, correlation
    )


def scalar(engine: Engine, sql: str, **parameters: Any) -> Any:
    with engine.connect() as connection:
        return connection.scalar(text(sql), parameters)


OUTPUTS = (
    "document_versions",
    "normalized_documents",
    "chunk_sets",
    "chunks",
    "embedding_sets",
    "embedding_vectors",
    "lexical_index_sets",
    "lineage_edges",
)


def outputs(engine: Engine) -> dict[str, int]:
    return {table: scalar(engine, f"SELECT count(*) FROM {table}") for table in OUTPUTS}


def point_count(services: Services, document: UUID) -> int:
    with services.engine.connect() as connection:
        [(model, model_id)] = connection.execute(
            text("SELECT model, model_id FROM embedding_models")
        ).all()
    collection = services.indexing.collection(model, model_id)
    points, _ = services.indexing.client.scroll(collection, limit=10_000, with_payload=True)
    return sum((point.payload or {})["document_id"] == str(document) for point in points)


# Outbox ---------------------------------------------------------------------------------


def test_an_event_commits_with_its_change_or_not_at_all(services: Services) -> None:
    engine = services.engine
    with (
        patch("ragforge.ingestion.service.emit", side_effect=RuntimeError("outbox")),
        pytest.raises(RuntimeError),
    ):
        upload(services, "# One\n\nText.\n")
    assert scalar(engine, "SELECT count(*) FROM documents") == 0
    assert scalar(engine, "SELECT count(*) FROM event_outbox") == 0

    result = upload(services, "# One\n\nText.\n")
    with (
        patch("ragforge.processing.stage.emit", side_effect=RuntimeError("outbox")),
        pytest.raises(RuntimeError),
    ):
        services.normalization.normalize(result.document_id)
    assert scalar(engine, "SELECT count(*) FROM normalized_documents") == 0
    assert scalar(engine, "SELECT count(*) FROM event_outbox") == 1


def test_only_real_changes_are_announced(services: Services, bus: Bus) -> None:
    first = upload(services, "# One\n\nText.\n")
    upload(services, "# One\n\nText.\n")
    services.ingestion.delete_document(first.document_id)
    services.ingestion.delete_document(first.document_id)
    upload(services, "# One\n\nText.\n")
    bus.drain()
    assert bus.types() == ["document.ingested", "document.deleted", "document.ingested"]


def test_events_off_writes_nothing(services: Services, settings: Settings) -> None:
    services.ingestion.settings = settings.model_copy(update={"events_enabled": False})
    upload(services, "# One\n\nText.\n")
    assert scalar(services.engine, "SELECT count(*) FROM event_outbox") == 0


def test_a_relay_that_dies_after_sending_publishes_the_same_event_again(
    services: Services, bus: Bus
) -> None:
    upload(services, "# One\n\nText.\n")
    sent: list[OutboxMessage] = []

    def send_then_die(messages: Sequence[OutboxMessage]) -> None:
        sent.extend(messages)
        raise ConnectionError("killed before the outbox was marked")

    with pytest.raises(ConnectionError):
        OutboxRelay(services.engine, send_then_die).drain_once()
    assert scalar(services.engine, "SELECT count(*) FROM event_outbox WHERE published_at IS NULL")
    bus.drain()
    assert [m.envelope.event_id for m in bus.log] == [m.envelope.event_id for m in sent]
    assert bus.relay.drain_once() == 0


def test_one_relay_is_active_at_a_time(services: Services, bus: Bus) -> None:
    upload(services, "# One\n\nText.\n")
    standby = Bus(services, bus.processors["embedding"].settings)

    def publish(messages: Sequence[OutboxMessage]) -> None:
        assert standby.relay.drain_once() == 0
        bus.publish(messages)

    bus.relay.publish = publish
    assert bus.relay.drain_once() == 1
    assert standby.log == []


def test_purge_keeps_unpublished_events_and_unfinished_deliveries(
    services: Services, bus: Bus
) -> None:
    upload(services, "# One\n\nText.\n")
    bus.run()
    upload(services, "# Two\n\nText.\n", "two.md")
    assert bus.relay.purge(3600) == 0
    assert bus.relay.purge(0) > 0
    assert scalar(services.engine, "SELECT count(*) FROM event_outbox") == 1
    assert scalar(services.engine, "SELECT count(*) FROM event_deliveries") == 0


# Consumers ------------------------------------------------------------------------------


def test_events_carry_a_document_through_the_batch_pipelines_stages(
    services: Services, bus: Bus
) -> None:
    correlation = uuid4()
    result = upload(services, "# One\n\nEvents and batches share services.\n", "a.md", correlation)
    bus.run()
    status = DocumentPipeline(services).status(result.document_id)
    assert status.complete
    assert Counter(bus.types()) == Counter(
        [
            "document.ingested",
            "document.normalized",
            "document.chunked",
            "document.lexically_indexed",
            "embedding.completed",
            "document.indexed",
        ]
    )
    # One correlation ID throughout, and each event names the one that caused it.
    events = {m.envelope.event_type: m.envelope for m in bus.log}
    assert {event.correlation_id for event in events.values()} == {correlation}
    causes = {name: event.causation_id for name, event in events.items()}
    assert causes["document.ingested"] is None
    assert causes["document.normalized"] == events["document.ingested"].event_id
    assert causes["embedding.completed"] == events["document.chunked"].event_id
    assert causes["document.indexed"] == events["embedding.completed"].event_id
    # The batch path finds nothing left to do.
    before = scalar(services.engine, "SELECT count(*) FROM pipeline_runs")
    reports = DocumentPipeline(services).run(result.document_id)
    assert {report.status for report in reports} == {"unchanged"}
    assert scalar(services.engine, "SELECT count(*) FROM pipeline_runs") == before


def test_events_for_work_a_batch_already_did_end_quietly(services: Services, bus: Bus) -> None:
    result = upload(services, "# One\n\nText.\n")
    DocumentPipeline(services).run(result.document_id)
    before = outputs(services.engine), scalar(services.engine, "SELECT count(*) FROM pipeline_runs")
    bus.run()
    assert len(bus.log) == 6  # what the batch announced, with no echo
    after = outputs(services.engine), scalar(services.engine, "SELECT count(*) FROM pipeline_runs")
    assert after == before


@pytest.mark.parametrize("seed", range(4))
def test_duplicate_and_out_of_order_events_leave_the_current_state_correct(
    services: Services, bus: Bus, seed: int
) -> None:
    """Three versions of one document, a second document, and a deletion, shuffled and tripled."""

    for body in ("# V1\n\nFirst.\n", "# V2\n\nSecond.\n", "# V3\n\nThird and current.\n"):
        current = upload(services, body)
    other = upload(services, "# Other\n\nUnrelated.\n", "other.md")
    gone = upload(services, "# Gone\n\nDeleted before it is processed.\n", "gone.md")
    services.ingestion.delete_document(gone.document_id)

    bus.run(random.Random(seed), copies=3)

    pipeline = DocumentPipeline(services)
    for result in (current, other):
        status = pipeline.status(result.document_id)
        assert status.complete and status.current_version_id == result.version_id
        assert point_count(services, result.document_id) == scalar(
            services.engine,
            "SELECT count(*) FROM chunks WHERE version_id = :id",
            id=result.version_id,
        )
    document = services.ingestion.get_document(gone.document_id)
    assert document.lifecycle_state == "deleted"
    assert not scalar(
        services.engine,
        "SELECT count(*) FROM normalized_documents WHERE document_id = :id",
        id=gone.document_id,
    )
    # One successful run per stage and input: no output was produced twice.
    assert not scalar(
        services.engine,
        "SELECT count(*) FROM (SELECT 1 FROM pipeline_runs WHERE stage <> 'ingestion' "
        "GROUP BY stage, input_id HAVING count(*) > 1) repeated",
    )
    assert not scalar(services.engine, "SELECT count(*) FROM dead_letters")
    assert {result for _, _, result in bus.handled} <= {"processed", "duplicate", "ignored"}


def test_a_version_made_current_again_resumes_where_it_was_left(
    services: Services, bus: Bus
) -> None:
    """V1 was only normalized when V2 replaced it. No stage of V1 announces that again."""

    first = upload(services, "# V1\n\nFirst.\n", correlation=(same := uuid4()))
    bus.drain()
    bus.deliver(bus.queue.pop(0))  # normalizes V1
    upload(services, "# V2\n\nSecond.\n", correlation=same)
    bus.run()  # V1's normalized event finds V2 current
    again = upload(services, "# V1\n\nFirst.\n", correlation=same)
    assert again.version_id == first.version_id and again.outcome == "unchanged"
    bus.run()
    status = DocumentPipeline(services).status(first.document_id)
    assert status.complete and status.current_version_id == first.version_id


def test_a_quarantined_document_stops_and_is_announced(services: Services, bus: Bus) -> None:
    result = upload(services, "\n \n", "blank.txt")
    bus.run()
    assert bus.types() == ["document.ingested", "document.quarantined"]
    assert bus.log[-1].topic == "documents.failed"
    assert bus.log[-1].envelope.payload["quarantine_id"]
    assert DocumentPipeline(services).status(result.document_id).stages[1].state == "quarantined"


def test_an_indexing_run_cut_short_after_writing_points_still_announces(
    services: Services, bus: Bus
) -> None:
    result = upload(services, "# One\n\nText.\n")
    with (
        patch("ragforge.embeddings.indexing.succeed", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        bus.run()
    # The killed consumer committed nothing, so the broker delivers the message again.
    last = next(m for m in bus.log if m.envelope.event_type == "embedding.completed")
    assert bus.deliver(last) == ["processed"]
    bus.run()
    assert "document.indexed" in bus.types()
    assert DocumentPipeline(services).status(result.document_id).complete


# Retries and dead letters ---------------------------------------------------------------


def index_down(times: int) -> Any:
    real, calls = IndexingService._upsert, Counter[str]()

    def upsert(self: IndexingService, plan: Any) -> int:
        calls["upsert"] += 1
        if calls["upsert"] <= times:
            raise DOWN
        return real(self, plan)

    return patch.object(IndexingService, "_upsert", upsert)


def test_a_transient_failure_is_retried_on_the_consumers_own_topic(
    services: Services, bus: Bus
) -> None:
    result = upload(services, "# One\n\nText.\n")
    with index_down(2):
        bus.run()
    retries = [message for message in bus.log if message.topic.startswith("retry.")]
    assert [(m.topic, m.attempt) for m in retries] == [("retry.indexing", 2), ("retry.indexing", 3)]
    assert len({message.envelope.event_id for message in retries}) == 1
    assert DocumentPipeline(services).status(result.document_id).complete
    assert not scalar(services.engine, "SELECT count(*) FROM dead_letters")
    # A late copy of an attempt whose successor already ran is dropped.
    assert bus.deliver(retries[0]) == ["duplicate"]


def test_retries_wait_in_the_outbox(services: Services, settings: Settings) -> None:
    slow = settings.model_copy(update={"events_retry_backoff_seconds": 60.0})
    bus = Bus(services, slow)
    upload(services, "# One\n\nText.\n")
    with index_down(1):
        bus.run()
    delay = scalar(
        services.engine,
        "SELECT EXTRACT(EPOCH FROM available_at - created_at) FROM event_outbox "
        "WHERE published_at IS NULL",
    )
    assert delay == 60
    status = DeadLetterQueue(services.engine).status()
    assert (status.outbox_pending, status.outbox_scheduled) == (0, 1)
    assert status.deliveries["indexing"] == {"retrying": 1}


def test_dead_letters_keep_the_failure_and_are_replayed_selectively(
    services: Services, bus: Bus
) -> None:
    correlation = uuid4()
    first = upload(services, "# One\n\nText.\n", "one.md", correlation)
    second = upload(services, "# Two\n\nMore text.\n", "two.md")
    with index_down(10**6):
        bus.run()
    queue = DeadLetterQueue(services.engine)
    letters = queue.list()
    assert {letter.document_id for letter in letters} == {first.document_id, second.document_id}
    [letter] = queue.list(DeadLetterFilter(document_id=first.document_id))
    assert (letter.consumer, letter.event_type) == ("indexing", "embedding.completed")
    assert (letter.attempts, letter.error_type) == (3, "ConnectionError")
    assert "SECRET" not in letter.model_dump_json()
    assert letter.correlation_id == correlation
    assert letter.topic == "retry.indexing"
    assert letter.first_failed_at < letter.last_failed_at
    assert letter.envelope and letter.envelope["event_id"] == str(letter.event_id)
    failed = scalar(
        services.engine, "SELECT status FROM pipeline_runs WHERE run_id = :id", id=letter.run_id
    )
    assert failed == "failed"
    assert bus.types().count("event.dead_lettered") == 2

    runs = "SELECT count(*) FROM pipeline_runs WHERE stage = :stage"
    before = {stage: scalar(services.engine, runs, stage=stage) for stage in CONSUMERS}
    replayed = queue.replay(letter.dead_letter_id, "vector store is back")
    assert (replayed.status, replayed.note) == ("replayed", "vector store is back")
    with pytest.raises(ConflictError):
        queue.replay(letter.dead_letter_id)
    bus.run()
    after = {stage: scalar(services.engine, runs, stage=stage) for stage in CONSUMERS}
    assert after == {**before, "indexing": before["indexing"] + 1}
    event = next(m for m in bus.log if m.envelope.event_id == replayed.replay_event_id)
    assert event.topic == "retry.indexing"
    assert event.envelope.causation_id == letter.event_id
    pipeline = DocumentPipeline(services)
    assert pipeline.status(first.document_id).complete
    assert not pipeline.status(second.document_id).complete
    assert [item.document_id for item in queue.list()] == [second.document_id]


def test_a_permanent_failure_is_not_retried(services: Services, bus: Bus) -> None:
    upload(services, "# One\n\nText.\n")
    with patch.object(ChunkingService, "_read_input", side_effect=ArtifactIntegrityError("digest")):
        bus.run()
    [letter] = DeadLetterQueue(services.engine).list()
    assert (letter.consumer, letter.attempts, letter.error_type) == (
        "chunking",
        1,
        "ArtifactIntegrityError",
    )
    assert not any(message.topic.startswith("retry.") for message in bus.log)


def test_unreadable_messages_are_kept_but_cannot_be_replayed(services: Services, bus: Bus) -> None:
    processor = bus.processors["embedding"]
    poison = Message("documents.chunked", 2, 41, b"\x00not json")
    assert processor.process(poison) == "dead"
    assert processor.process(poison) == "dead"
    queue = DeadLetterQueue(services.engine)
    [letter] = queue.list()
    assert (letter.partition, letter.message_offset, letter.envelope) == (2, 41, None)
    stored = scalar(services.engine, "SELECT message FROM dead_letters")
    assert bytes(stored) == b"\x00not json"
    with pytest.raises(ConflictError):
        queue.replay(letter.dead_letter_id)
    assert queue.replay_matching(DeadLetterFilter()) == []
    with pytest.raises(ValueError):
        queue.discard(letter.dead_letter_id, " ")
    assert queue.discard(letter.dead_letter_id, "producer bug").status == "discarded"
    assert queue.list() == []


def test_an_unsupported_payload_version_waits_for_an_upgrade(services: Services, bus: Bus) -> None:
    result = upload(services, "# One\n\nText.\n")
    bus.drain()
    [message] = bus.queue
    data = {**orjson.loads(message.envelope.dump()), "schema_version": 2}
    bus.queue.clear()
    processor = bus.processors["normalization"]
    assert processor.process(Message(message.topic, 0, 0, orjson.dumps(data))) == "dead"
    queue = DeadLetterQueue(services.engine)
    [letter] = queue.list()
    assert letter.error_message == "unsupported schema version 2 of document.ingested."
    # An upgraded consumer reads version 2, so the kept event can be replayed.
    queue.replay(letter.dead_letter_id)
    from ragforge.domain.events import EVENT_SPECS, DocumentIngestedV1

    payloads = EVENT_SPECS[EventType.DOCUMENT_INGESTED].payloads
    with patch.dict(payloads, {2: DocumentIngestedV1}):  # type: ignore[arg-type]
        bus.run()
    assert DocumentPipeline(services).status(result.document_id).complete


def test_an_event_that_keeps_killing_its_consumer_is_buried(
    services: Services, settings: Settings, bus: Bus
) -> None:
    upload(services, "# One\n\nText.\n")
    bus.drain()
    message = as_message(bus.queue[0])
    results = []
    with patch.object(NormalizationService, "normalize", side_effect=KeyboardInterrupt):
        for _ in range(settings.events_max_interruptions):
            # A new process each time, as after a crash.
            with pytest.raises(KeyboardInterrupt):
                EventProcessor(services, settings, "normalization").process(message)
        results.append(EventProcessor(services, settings, "normalization").process(message))
    assert results == ["dead"]
    [letter] = DeadLetterQueue(services.engine).list()
    assert letter.error_type == "ConsumerInterrupted"


def test_a_database_outage_is_not_counted_as_a_crash(
    services: Services, settings: Settings, bus: Bus
) -> None:
    result = upload(services, "# One\n\nText.\n")
    bus.drain()
    message = as_message(bus.queue[0])
    processor = bus.processors["normalization"]
    outage = OperationalError("UPDATE", {}, Exception("connection lost"))
    with patch.object(EventProcessor, "_complete", side_effect=outage):
        for _ in range(settings.events_max_interruptions + 2):
            with pytest.raises(OperationalError):
                processor.process(message)
    assert processor.process(message) == "processed"
    bus.queue.clear()
    bus.run()
    assert DocumentPipeline(services).status(result.document_id).complete


# Interfaces -----------------------------------------------------------------------------


@pytest.fixture
def dead_letter(services: Services, bus: Bus) -> UUID:
    upload(services, "# One\n\nText.\n")
    with index_down(10**6):
        bus.run()
    return DeadLetterQueue(services.engine).list()[0].dead_letter_id


@pytest.fixture
def client(services: Services) -> Iterator[TestClient]:
    api = create_app(
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
    )
    with TestClient(api) as opened:
        yield opened


def test_api_lists_and_replays_dead_letters(
    client: TestClient, services: Services, bus: Bus, dead_letter: UUID
) -> None:
    assert client.get("/events/status").json()["open_dead_letters"] == 1
    [listed] = client.get("/events/dead-letters", params={"consumer": "indexing"}).json()
    assert listed["dead_letter_id"] == str(dead_letter)
    assert client.get("/events/dead-letters", params={"consumer": "chunking"}).json() == []
    assert client.get(f"/pipeline/runs/{listed['run_id']}").json()["attempts"]
    assert client.get(f"/events/dead-letters/{uuid4()}").status_code == 404
    assert client.post("/events/dead-letters/replay", json={}).status_code == 422
    body = {"where": {"error_type": "ConnectionError"}}
    assert client.post("/events/dead-letters/replay", json=body).json() == {
        "replayed": [str(dead_letter)]
    }
    assert client.post(f"/events/dead-letters/{dead_letter}/replay").status_code == 409
    discard = client.post(f"/events/dead-letters/{dead_letter}/discard", json={"note": "late"})
    assert discard.status_code == 409
    bus.run()
    assert "document.indexed" in bus.types()
    assert client.get(f"/events/dead-letters/{dead_letter}").json()["status"] == "replayed"


def test_cli_lists_replays_and_discards_dead_letters(
    services: Services, settings: Settings, dead_letter: UUID
) -> None:
    runner = CliRunner()
    with (
        patch("ragforge.cli.get_settings", return_value=settings),
        patch("ragforge.cli.make_engine", return_value=services.engine),
        patch.object(services.engine, "dispose"),
    ):
        listed = runner.invoke(app, ["events", "dead-letters", "--consumer", "indexing"])
        assert orjson.loads(listed.stdout.splitlines()[-1])["dead_letter_id"] == str(dead_letter)
        assert runner.invoke(app, ["events", "replay"]).exit_code == 2
        assert runner.invoke(app, ["events", "replay", "--all", str(uuid4())]).exit_code == 2
        assert runner.invoke(app, ["events", "replay", str(uuid4())]).exit_code == 2
        replayed = runner.invoke(app, ["events", "replay", "--consumer", "indexing"])
        assert replayed.stdout.splitlines()[-1] == str(dead_letter)
        again = runner.invoke(app, ["events", "discard", str(dead_letter), "--note", "late"])
        assert again.exit_code == 2
        status = runner.invoke(app, ["events", "status"])
        assert orjson.loads(status.stdout.splitlines()[-1])["outbox_pending"] == 1


def test_state_metrics_show_the_event_path(services: Services, dead_letter: UUID) -> None:
    upload(services, "# Two\n\nText.\n", "two.md")
    collector = StateCollector(services.engine, services.ingestion.settings, cache_seconds=0)
    samples = {
        (sample.name, *sample.labels.values()): sample.value
        for family in collector.collect()
        for sample in family.samples
    }
    assert samples[("ragforge_state_scrape_success",)] == 1
    assert samples[("ragforge_dead_letters_open", "indexing")] == 1
    assert samples[("ragforge_dead_letters_open", "embedding")] == 0
    assert samples[("ragforge_event_deliveries", "indexing", "dead")] == 1
    assert samples[("ragforge_event_deliveries", "embedding", "processed")] == 1
    assert samples[("ragforge_outbox_pending",)] == 1
    assert samples[("ragforge_outbox_oldest_pending_seconds",)] >= 0


# Migration ------------------------------------------------------------------------------


def test_event_migration_refuses_to_lose_events_then_reapplies(
    services: Services, bus: Bus
) -> None:
    def migrate(target: str) -> None:
        with services.engine.begin() as connection:
            config = Config("alembic.ini")
            config.attributes["connection"] = connection
            (command.upgrade if target == "head" else command.downgrade)(config, target)

    upload(services, "# One\n\nText.\n")
    with pytest.raises(DBAPIError, match="refuses to discard unpublished rows"):
        migrate("0008")
    with index_down(10**6):
        bus.run()
    with pytest.raises(DBAPIError, match="refuses to discard open rows of dead_letters"):
        migrate("0008")
    queue = DeadLetterQueue(services.engine)
    queue.discard(queue.list()[0].dead_letter_id, "test")
    migrate("0008")
    assert "event_outbox" not in inspect(services.engine).get_table_names()
    migrate("head")
    assert {"event_outbox", "event_deliveries", "dead_letters"} <= set(
        inspect(services.engine).get_table_names()
    )
