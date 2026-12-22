"""Event contracts, consumer topology, and the parts of the broker adapter that need no broker."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

from ragforge.config import Settings
from ragforge.domain.events import (
    COMPLETED_EVENTS,
    EVENT_SPECS,
    EventContractError,
    EventType,
    parse_envelope,
)
from ragforge.events.consumer import CONSUMERS, HANDLED, descendants, topics_of
from ragforge.orchestration.pipeline import STAGES, UPSTREAM

FIXTURES = Path(__file__).parents[1] / "fixtures" / "events"


def envelope(**changes: Any) -> bytes:
    data = orjson.loads((FIXTURES / "document.chunked.v1.json").read_bytes())
    return orjson.dumps({**data, **changes})


@pytest.mark.parametrize(
    ("event_type", "version"),
    [
        (event_type, version)
        for event_type, spec in EVENT_SPECS.items()
        for version in spec.payloads
    ],
)
def test_published_schemas_are_frozen(event_type: EventType, version: int) -> None:
    """Brokers hold messages from older releases. A changed field needs a new version."""

    golden = (FIXTURES / f"{event_type.value}.v{version}.json").read_bytes()
    event = parse_envelope(golden)
    assert type(event.body()) is EVENT_SPECS[event_type].payloads[version]
    assert orjson.loads(event.dump()) == orjson.loads(golden)
    assert event.body().model_dump(mode="json") == event.payload


def test_every_event_type_has_a_topic_and_every_stage_a_completion_event() -> None:
    assert set(EVENT_SPECS) == set(EventType)
    assert set(COMPLETED_EVENTS) == set(STAGES) - {"ingestion"}


def test_readers_ignore_fields_added_by_a_newer_producer() -> None:
    data = orjson.loads(envelope())
    data["added_later"] = 1
    data["payload"]["added_later"] = 1
    parse_envelope(orjson.dumps(data)).body()


@pytest.mark.parametrize(
    "value",
    [
        None,
        b"",
        b"\xff\xfe",
        b"[]",
        b"{}",
        envelope(envelope_version=2),
        envelope(event_id="not-a-uuid-SECRET"),
        envelope(schema_version=0),
    ],
)
def test_unreadable_messages_are_refused_without_quoting_them(value: bytes | None) -> None:
    with pytest.raises(EventContractError) as caught:
        parse_envelope(value)
    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize(
    "changes",
    [{"schema_version": 99}, {"event_type": "document.unheard_of"}, {"payload": {"stage": 1}}],
)
def test_a_readable_envelope_with_an_unusable_payload_is_refused_later(
    changes: dict[str, Any],
) -> None:
    event = parse_envelope(envelope(**changes))
    with pytest.raises(EventContractError):
        event.body()


def test_each_consumer_follows_its_upstream_stage() -> None:
    assert set(CONSUMERS) == set(STAGES) - {"ingestion"}
    for stage in CONSUMERS:
        upstream = UPSTREAM[stage]
        expected = (
            EventType.DOCUMENT_INGESTED if upstream == "ingestion" else COMPLETED_EVENTS[upstream]  # type: ignore[index]
        )
        assert HANDLED[stage] == expected
        assert topics_of(stage) == (EVENT_SPECS[expected].topic, f"retry.{stage}")


def test_descendants_are_transitive() -> None:
    assert descendants("normalization") == {"chunking", "lexical_indexing", "embedding", "indexing"}
    assert descendants("embedding") == {"indexing"}
    assert descendants("indexing") == set() == descendants("lexical_indexing")


# Broker adapter -------------------------------------------------------------------------


def record(**changes: Any) -> SimpleNamespace:
    values = {
        "topic": "ragforge.documents.chunked",
        "partition": 0,
        "offset": 7,
        "value": b"{}",
        "headers": (),
    }
    return SimpleNamespace(**{**values, **changes})


class FakeProcessor:
    consumer = "embedding"

    def __init__(self, failures: int = 0) -> None:
        self.failures = failures
        self.messages: list[Any] = []

    def process(self, message: Any) -> str:
        self.messages.append(message)
        if len(self.messages) <= self.failures:
            raise ConnectionError("database unavailable")
        return "processed"


class FakeConsumer:
    def __init__(self, assigned: set[Any]) -> None:
        self.assigned = assigned
        self.committed: list[int] = []

    def assignment(self) -> set[Any]:
        return self.assigned

    async def commit(self, offsets: dict[Any, int]) -> None:
        self.committed.extend(offsets.values())


@pytest.fixture
def broker(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("aiokafka")
    from ragforge.events import broker

    monkeypatch.setattr(broker, "_backoff", lambda failures: 0.0)
    return broker


def test_an_unrecorded_outcome_is_retried_before_the_offset_is_committed(broker: Any) -> None:
    processor, consumer = FakeProcessor(failures=2), FakeConsumer({"p"})
    worker = broker.Worker(processor, Settings(_env_file=None))
    asyncio.run(worker._handle_partition(consumer, "p", [record()], asyncio.Event()))
    assert len(processor.messages) == 3
    assert consumer.committed == [8]
    assert processor.messages[0].topic == "documents.chunked"


def test_a_partition_lost_in_a_rebalance_is_not_worked_on(broker: Any) -> None:
    processor, consumer = FakeProcessor(), FakeConsumer(set())
    worker = broker.Worker(processor, Settings(_env_file=None))
    asyncio.run(worker._handle_partition(consumer, "p", [record()], asyncio.Event()))
    assert processor.messages == [] and consumer.committed == []


def test_stopping_during_an_outage_leaves_the_message_uncommitted(broker: Any) -> None:
    async def scenario() -> tuple[FakeProcessor, FakeConsumer]:
        stop = asyncio.Event()
        processor, consumer = FakeProcessor(failures=10**6), FakeConsumer({"p"})
        worker = broker.Worker(processor, Settings(_env_file=None))
        asyncio.get_running_loop().call_later(0.05, stop.set)
        await worker._handle_partition(consumer, "p", [record()], stop)
        return processor, consumer

    processor, consumer = asyncio.run(scenario())
    assert processor.messages and consumer.committed == []


@pytest.mark.parametrize(
    ("headers", "attempt"),
    [
        ((), 1),
        ((("ragforge-attempt", b"4"),), 4),
        ((("ragforge-attempt", b"0"),), 1),
        ((("ragforge-attempt", b"x"),), 1),
    ],
)
def test_attempt_header(broker: Any, headers: Any, attempt: int) -> None:
    assert broker._attempt(headers) == attempt


def test_topics_carry_the_prefix_and_cover_every_consumer(broker: Any) -> None:
    settings = Settings(_env_file=None, events_topic_prefix="blue")
    names = [broker.topic_name(settings, topic) for topic in broker.all_topics()]
    assert len(names) == len(set(names))
    assert {"blue.documents.raw", "blue.documents.failed", "blue.retry.embedding"} <= set(names)


def test_consumers_refuse_to_run_when_events_are_off() -> None:
    from ragforge.events.consumer import EventProcessor

    services: Any = SimpleNamespace(
        ingestion=SimpleNamespace(settings=Settings(_env_file=None, events_enabled=False))
    )
    with pytest.raises(ValueError, match="RAGFORGE_EVENTS_ENABLED"):
        EventProcessor(services, Settings(_env_file=None), "embedding")
