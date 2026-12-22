"""Redpanda/Kafka adapter: topics, the relay's producer, and the consumer loops.

Needs the ``streaming`` extra. Everything that decides an event's fate lives in
`events.outbox` and `events.consumer`; this module only moves bytes, so those are tested
without a broker.

Offsets are committed after an event's outcome is durable in PostgreSQL. A consumer
killed at any point is replaced by its group, which redelivers what was not committed.
Handling runs in a worker thread, so heartbeats continue during a long stage.
"""

import asyncio
import signal
from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from types import FrameType
from typing import Any

import structlog
from aiokafka import AIOKafkaConsumer, AIOKafkaProducer, ConsumerRecord, TopicPartition
from aiokafka.admin import AIOKafkaAdminClient, NewTopic
from aiokafka.errors import KafkaError, TopicAlreadyExistsError, for_code
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from ragforge.config import Settings
from ragforge.domain.events import EVENT_SPECS
from ragforge.events.consumer import CONSUMERS, EventProcessor, Message, retry_topic, topics_of
from ragforge.events.outbox import OutboxMessage, OutboxRelay
from ragforge.observability.tracing import flush_tracing

ATTEMPT_HEADER = "ragforge-attempt"
TYPE_HEADER = "ragforge-event-type"
POLL_RECORDS = 50
PUBLISH_TIMEOUT_SECONDS = 60.0
PURGE_INTERVAL_SECONDS = 3600.0
MAX_BACKOFF_SECONDS = 30.0
logger = structlog.get_logger()


def topic_name(settings: Settings, topic: str) -> str:
    return f"{settings.events_topic_prefix}.{topic}"


def all_topics() -> list[str]:
    """Every logical topic: one per event stream, and one retry topic per consumer."""

    return sorted({spec.topic for spec in EVENT_SPECS.values()}) + [
        retry_topic(consumer) for consumer in CONSUMERS
    ]


async def ensure_topics(settings: Settings) -> list[str]:
    """Create the topics that do not exist and return their names. Existing ones are kept."""

    admin = AIOKafkaAdminClient(bootstrap_servers=settings.kafka_bootstrap_servers)
    await admin.start()
    try:
        response = await admin.create_topics(
            [
                NewTopic(
                    topic_name(settings, topic),
                    settings.events_partitions,
                    settings.events_replication_factor,
                )
                for topic in all_topics()
            ]
        )
    finally:
        await admin.close()
    created = []
    for name, code, *_ in response.topic_errors:
        if code == 0:
            created.append(name)
        elif for_code(code) is not TopicAlreadyExistsError:
            raise for_code(code)(f"could not create topic {name}")
    return created


class Publisher:
    """Sends outbox batches from the relay's thread through a producer on the event loop."""

    def __init__(
        self, settings: Settings, producer: AIOKafkaProducer, loop: asyncio.AbstractEventLoop
    ) -> None:
        self.settings = settings
        self.producer = producer
        self.loop = loop

    def __call__(self, messages: Sequence[OutboxMessage]) -> None:
        future = asyncio.run_coroutine_threadsafe(self._send(messages), self.loop)
        try:
            future.result(PUBLISH_TIMEOUT_SECONDS)
        except TimeoutError:
            future.cancel()
            raise

    async def _send(self, messages: Sequence[OutboxMessage]) -> None:
        acknowledgements = [
            await self.producer.send(
                topic_name(self.settings, message.topic),
                key=str(message.document_id).encode(),
                value=message.envelope.dump(),
                headers=[
                    (TYPE_HEADER, message.envelope.event_type.encode()),
                    (ATTEMPT_HEADER, str(message.attempt).encode()),
                ],
            )
            for message in messages
        ]
        await asyncio.gather(*acknowledgements)


async def run_relay(engine: Engine, settings: Settings, stop: asyncio.Event) -> None:
    """Publish the outbox until stopped.

    A broker or database outage is waited out: the events stay in the outbox, and each
    retry uses a new producer, because an idempotent one can fail for good.
    """

    loop = asyncio.get_running_loop()
    purge_at = loop.time()

    async def publish(connected: Callable[[], None]) -> None:
        nonlocal purge_at
        await ensure_topics(settings)
        producer = AIOKafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers, acks="all", enable_idempotence=True
        )
        try:
            await producer.start()
            relay = OutboxRelay(engine, Publisher(settings, producer, loop))
            while not stop.is_set():
                published = await asyncio.to_thread(relay.drain_once)
                connected()
                if loop.time() >= purge_at:
                    await asyncio.to_thread(relay.purge, settings.events_retention_seconds)
                    purge_at = loop.time() + PURGE_INTERVAL_SECONDS
                if published:
                    logger.info("outbox_published", count=published)
                else:
                    await _pause(stop, settings.events_relay_poll_seconds)
        finally:
            await producer.stop()

    await _persist("relay", publish, stop)


async def _persist(
    name: str, connect: Callable[[Callable[[], None]], Awaitable[None]], stop: asyncio.Event
) -> None:
    """Run `connect` until stopped, reconnecting with backoff whenever it fails.

    It calls the function it is given once it works, which resets the backoff.
    """

    failures = 0

    def connected() -> None:
        nonlocal failures
        failures = 0

    while not stop.is_set():
        try:
            await connect(connected)
        except (KafkaError, SQLAlchemyError, OSError) as error:
            failures += 1
            delay = _backoff(failures)
            logger.warning(
                "event_stream_interrupted",
                component=name,
                error_type=type(error).__name__,
                delay_seconds=delay,
            )
            await _pause(stop, delay)


class Worker:
    """One member of one consumer's group."""

    def __init__(self, processor: EventProcessor, settings: Settings) -> None:
        self.processor = processor
        self.settings = settings
        self.prefix = f"{settings.events_topic_prefix}."

    async def run(self, stop: asyncio.Event) -> None:
        """Handle messages until stopped, finishing the one in progress."""

        await _persist(self.processor.consumer, lambda ok: self._consume(ok, stop), stop)

    async def _consume(self, connected: Callable[[], None], stop: asyncio.Event) -> None:
        stage = self.processor.consumer
        await ensure_topics(self.settings)
        consumer = AIOKafkaConsumer(
            *(topic_name(self.settings, topic) for topic in topics_of(stage)),
            bootstrap_servers=self.settings.kafka_bootstrap_servers,
            group_id=topic_name(self.settings, stage),
            enable_auto_commit=False,
            auto_offset_reset="earliest",
            max_poll_interval_ms=self.settings.events_max_handling_seconds * 1000,
            rebalance_timeout_ms=60_000,
        )
        try:
            await consumer.start()
            logger.info("consumer_started", consumer=stage)
            while not stop.is_set():
                batches = await consumer.getmany(timeout_ms=500, max_records=POLL_RECORDS)
                connected()
                for partition, records in batches.items():
                    await self._handle_partition(consumer, partition, records, stop)
        finally:
            await consumer.stop()
            logger.info("consumer_stopped", consumer=stage)

    async def _handle_partition(
        self,
        consumer: AIOKafkaConsumer,
        partition: TopicPartition,
        records: Iterable[ConsumerRecord],
        stop: asyncio.Event,
    ) -> None:
        for record in records:
            # A partition lost in a rebalance belongs to another member now.
            if stop.is_set() or partition not in consumer.assignment():
                return
            if not await self._handle(record, stop):
                return
            try:
                await consumer.commit({partition: record.offset + 1})
            except KafkaError as error:
                # The outcome is recorded, so whoever is redelivered this message drops it.
                logger.warning("offset_commit_failed", error_type=type(error).__name__)

    async def _handle(self, record: ConsumerRecord, stop: asyncio.Event) -> bool:
        """Process one record until its outcome is recorded; False when stopped before."""

        message = Message(
            topic=record.topic.removeprefix(self.prefix),
            partition=record.partition,
            offset=record.offset,
            value=record.value,
            attempt=_attempt(record.headers),
        )
        failures = 0
        while not stop.is_set():
            try:
                await asyncio.to_thread(self.processor.process, message)
                return True
            except Exception as error:
                # The database could not record an outcome. Skipping would lose the event.
                failures += 1
                delay = _backoff(failures)
                logger.error(
                    "event_outcome_unrecorded",
                    consumer=self.processor.consumer,
                    error_type=type(error).__name__,
                    delay_seconds=delay,
                )
                await _pause(stop, delay)
        return False


async def run_workers(
    processors: Sequence[EventProcessor], settings: Settings, stop: asyncio.Event
) -> None:
    """One consumer per processor. An unexpected error in one stops all and is raised."""

    async with asyncio.TaskGroup() as group:
        for processor in processors:
            group.create_task(Worker(processor, settings).run(stop))


@contextmanager
def stop_on_signal(stop: asyncio.Event) -> Iterator[None]:
    """Set `stop` on the first SIGINT/SIGTERM; a second one takes its default effect."""

    loop = asyncio.get_running_loop()
    previous: dict[int, Any] = {}

    def handle(number: int, frame: FrameType | None) -> None:
        signal.signal(number, previous[number] or signal.SIG_DFL)
        loop.call_soon_threadsafe(stop.set)

    # loop.add_signal_handler does not exist on Windows; SIGBREAK exists only there.
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        if (number := getattr(signal, name, None)) is not None:
            previous[number] = signal.signal(number, handle)
    try:
        yield
    finally:
        for number, original in previous.items():
            signal.signal(number, original or signal.SIG_DFL)


def serve(run: Callable[[asyncio.Event], Any]) -> None:
    """Run a relay or workers in this process until a signal stops them."""

    async def main() -> None:
        stop = asyncio.Event()
        with stop_on_signal(stop):
            await run(stop)

    try:
        asyncio.run(main())
    finally:
        flush_tracing()


def _attempt(headers: Sequence[tuple[str, bytes]]) -> int:
    for name, value in headers:
        if name == ATTEMPT_HEADER and value.isdigit():
            return max(1, int(value))
    return 1


def _backoff(failures: int) -> float:
    return float(min(0.5 * 2 ** min(failures - 1, 10), MAX_BACKOFF_SECONDS))


async def _pause(stop: asyncio.Event, seconds: float) -> None:
    try:
        await asyncio.wait_for(stop.wait(), seconds)
    except TimeoutError:
        return
