"""Idempotent handling of one delivered message, independent of the broker client.

An event says that something happened to a document; it does not carry the state to
apply. A consumer therefore runs its stage for the document's *current* version through
`DocumentPipeline`, the same checkpointed services the CLI, API, and Dagster call. A
stale or out-of-order event finds the work done, or not yet due, and changes nothing.

`event_deliveries` remembers each event per consumer:

- A redelivered event whose outcome is recorded is dropped.
- A transient failure schedules the next attempt through the outbox, in the transaction
  that records the failure, on a retry topic only this consumer reads.
- A permanent failure, or the last transient one, becomes a dead letter.
- An event whose handling keeps being cut short (it may crash its consumer) becomes a
  dead letter too, instead of being redelivered forever.

`process` returns only after the outcome is durable, so the caller may then commit the
offset. It raises when the outcome could not be recorded; the message must be kept.
"""

import time
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

import structlog
from opentelemetry.trace import SpanKind
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.events import (
    COMPLETED_EVENTS,
    EVENT_SPECS,
    EventContractError,
    EventEnvelope,
    EventType,
    StageCompletedV1,
    parse_envelope,
)
from ragforge.events import dead_letters
from ragforge.events.outbox import caused_by, emit, enqueue
from ragforge.observability.tracing import correlation_scope, span
from ragforge.orchestration.pipeline import (
    STAGES,
    UPSTREAM,
    DocumentPipeline,
    Services,
    Stage,
    StageReport,
)
from ragforge.processing.stage import is_transient, persistable_message

Disposition = Literal["processed", "duplicate", "ignored", "retrying", "dead"]
INTERRUPTED = "ConsumerInterrupted"
logger = structlog.get_logger()

HANDLED: dict[Stage, EventType] = {
    "normalization": EventType.DOCUMENT_INGESTED,
    "chunking": EventType.DOCUMENT_NORMALIZED,
    "lexical_indexing": EventType.DOCUMENT_CHUNKED,
    "embedding": EventType.DOCUMENT_CHUNKED,
    "indexing": EventType.EMBEDDING_COMPLETED,
}
"""The event that makes each stage due. A consumer is named after its stage."""
CONSUMERS: tuple[Stage, ...] = tuple(HANDLED)


def retry_topic(consumer: str) -> str:
    return f"retry.{consumer}"


def topics_of(consumer: Stage) -> tuple[str, str]:
    """The logical topics a consumer reads: its event's topic and its own retries."""

    return EVENT_SPECS[HANDLED[consumer]].topic, retry_topic(consumer)


def descendants(stage: Stage) -> set[Stage]:
    found: set[Stage] = set()
    for candidate in STAGES:  # in dependency order
        upstream = UPSTREAM[candidate]
        if upstream == stage or upstream in found:
            found.add(candidate)
    return found


@dataclass(frozen=True)
class Message:
    """One delivered record. `topic` is logical, without the configured prefix."""

    topic: str
    partition: int
    offset: int
    value: bytes | None
    attempt: int = 1


class EventProcessor:
    """Handles the messages of one consumer (one pipeline stage)."""

    def __init__(self, services: Services, settings: Settings, consumer: Stage) -> None:
        if not services.ingestion.settings.events_enabled:
            raise ValueError("consumers need RAGFORGE_EVENTS_ENABLED=true to continue the pipeline")
        self.pipeline = DocumentPipeline(services)
        self.settings = settings
        self.consumer = consumer
        self.descendants = descendants(consumer)
        # Attempts this process finished but could not record, so a redelivery of one is
        # not mistaken for a crash.
        self._unrecorded: set[tuple[UUID, int]] = set()

    @property
    def engine(self) -> Engine:
        return self.pipeline.services.engine

    def process(self, message: Message) -> Disposition:
        try:
            event = parse_envelope(message.value)
        except EventContractError as error:
            return self._reject_unreadable(message, error)
        if event.event_type != HANDLED[self.consumer]:
            return "ignored"
        with (
            correlation_scope(event.correlation_id),
            caused_by(event.event_id),
            span(
                "event.handle",
                {
                    "ragforge.consumer": self.consumer,
                    "ragforge.event_id": str(event.event_id),
                    "ragforge.event_type": event.event_type,
                    "ragforge.document_id": str(event.aggregate_id),
                    "ragforge.event_attempt": message.attempt,
                },
                kind=SpanKind.CONSUMER,
            ) as current,
            structlog.contextvars.bound_contextvars(
                consumer=self.consumer,
                event_id=str(event.event_id),
                event_type=event.event_type,
                document_id=str(event.aggregate_id),
            ),
        ):
            started = time.perf_counter()
            try:
                disposition = self._process(message, event)
            except Exception:
                self._unrecorded.add((event.event_id, message.attempt))
                raise
            self._unrecorded.discard((event.event_id, message.attempt))
            current.set_attribute("ragforge.disposition", disposition)
            logger.info(
                "event_handled",
                disposition=disposition,
                attempt=message.attempt,
                duration_seconds=round(time.perf_counter() - started, 6),
            )
            return disposition

    def _process(self, message: Message, event: EventEnvelope) -> Disposition:
        proceed = self._begin(message, event)
        if proceed is not None:
            return proceed
        try:
            event.body()
            report = self.pipeline.run_stage(
                self.consumer, event.aggregate_id, event.correlation_id
            )
            # Read before the outcome is recorded, so a failed read is retried like the stage.
            continues = report.status == "unchanged" and self._due_downstream(event.aggregate_id)
        except Exception as error:
            return self._fail(message, event, error)
        with self.engine.begin() as connection:
            self._complete(connection, event, report, continues)
        return "processed"

    def _begin(self, message: Message, event: EventEnvelope) -> Disposition | None:
        """Claim this attempt; a disposition when there is nothing (more) to do for it."""

        key = {"consumer": self.consumer, "event": event.event_id}
        with self.engine.begin() as connection:
            inserted = connection.execute(
                text(
                    "INSERT INTO event_deliveries (consumer, event_id, event_type, document_id, "
                    "correlation_id, status, attempt) VALUES (:consumer, :event, :type, "
                    ":document, :correlation, 'processing', :attempt) "
                    "ON CONFLICT (consumer, event_id) DO NOTHING RETURNING 1"
                ),
                {
                    **key,
                    "type": event.event_type,
                    "document": event.aggregate_id,
                    "correlation": event.correlation_id,
                    "attempt": message.attempt,
                },
            ).first()
            if inserted is not None:
                return None
            status, attempt, interruptions = connection.execute(
                text(
                    "SELECT status, attempt, interruptions FROM event_deliveries "
                    "WHERE consumer = :consumer AND event_id = :event FOR UPDATE"
                ),
                key,
            ).one()
            if status in ("processed", "dead") or message.attempt < attempt:
                return "duplicate"
            if message.attempt == attempt:
                if status == "retrying":
                    return "duplicate"  # this attempt failed and its successor is scheduled
                # Still `processing`: an earlier delivery of this attempt never finished.
                if (event.event_id, message.attempt) not in self._unrecorded:
                    interruptions += 1
            else:
                interruptions = 0
            connection.execute(
                text(
                    "UPDATE event_deliveries SET status = 'processing', attempt = :attempt, "
                    "interruptions = :interruptions, updated_at = now() "
                    "WHERE consumer = :consumer AND event_id = :event"
                ),
                {**key, "attempt": message.attempt, "interruptions": interruptions},
            )
            if interruptions >= self.settings.events_max_interruptions:
                self._bury(
                    connection,
                    message,
                    event,
                    INTERRUPTED,
                    f"Handling was cut short {interruptions} times without an outcome; "
                    "the event may crash its consumer.",
                )
                return "dead"
        return None

    def _due_downstream(self, document: UUID) -> bool:
        """Whether a later stage still waits for this one's output.

        A stage that ran announces its output itself. One that was already done must be
        announced again here, for example when an old version becomes current again, but
        only if someone still needs it: otherwise each event would be echoed to the end
        of a finished pipeline.
        """

        if not self.descendants:
            return False
        return any(
            checkpoint.stage in self.descendants and checkpoint.state == "pending"
            for checkpoint in self.pipeline.status(document).stages
        )

    def _complete(
        self, connection: Connection, event: EventEnvelope, report: StageReport, continues: bool
    ) -> None:
        connection.execute(
            text(
                "UPDATE event_deliveries SET status = 'processed', outcome = :outcome, "
                "run_id = :run, updated_at = now() "
                "WHERE consumer = :consumer AND event_id = :event"
            ),
            {
                "consumer": self.consumer,
                "event": event.event_id,
                "outcome": report.status,
                "run": report.run_id,
            },
        )
        if continues and report.output_id is not None and report.input_id is not None:
            emit(
                connection,
                COMPLETED_EVENTS[self.consumer],
                StageCompletedV1(
                    stage=self.consumer,
                    input_id=report.input_id,
                    output_id=report.output_id,
                    run_id=report.run_id,
                ),
                source_id=event.event_id,
                document_id=event.aggregate_id,
                correlation_id=event.correlation_id,
            )

    def _fail(self, message: Message, event: EventEnvelope, error: Exception) -> Disposition:
        error_type = type(error).__name__
        error_message = (
            f"{error}."
            if isinstance(error, EventContractError)
            else persistable_message(self.consumer, error)
        )
        retry = is_transient(error) and message.attempt < self.settings.events_max_attempts
        with self.engine.begin() as connection:
            if not retry:
                self._bury(connection, message, event, error_type, error_message)
                return "dead"
            self._mark_failed(connection, event, "retrying", error_type, error_message)
            delay = min(
                self.settings.events_retry_backoff_seconds * 2 ** (message.attempt - 1),
                self.settings.events_retry_max_seconds,
            )
            enqueue(
                connection,
                event,
                topic=retry_topic(self.consumer),
                message_key=f"{event.event_id}:{self.consumer}:{message.attempt + 1}",
                attempt=message.attempt + 1,
                delay_seconds=delay,
            )
        logger.warning("event_retry_scheduled", error_type=error_type, delay_seconds=delay)
        return "retrying"

    def _mark_failed(
        self,
        connection: Connection,
        event: EventEnvelope,
        status: Literal["retrying", "dead"],
        error_type: str,
        error_message: str,
    ) -> None:
        connection.execute(
            text(
                "UPDATE event_deliveries SET status = :status, error_type = :error_type, "
                "error_message = :error_message, "
                "first_failed_at = COALESCE(first_failed_at, clock_timestamp()), "
                "last_failed_at = clock_timestamp(), updated_at = now() "
                "WHERE consumer = :consumer AND event_id = :event"
            ),
            {
                "consumer": self.consumer,
                "event": event.event_id,
                "status": status,
                "error_type": error_type,
                "error_message": error_message,
            },
        )

    def _bury(
        self,
        connection: Connection,
        message: Message,
        event: EventEnvelope,
        error_type: str,
        error_message: str,
    ) -> None:
        self._mark_failed(connection, event, "dead", error_type, error_message)
        dead_letters.record(
            connection,
            self.consumer,
            message.topic,
            message.partition,
            message.offset,
            event,
            message.value or b"",
        )
        logger.error("event_dead_lettered", error_type=error_type, attempts=message.attempt)

    def _reject_unreadable(self, message: Message, error: EventContractError) -> Disposition:
        with self.engine.begin() as connection:
            dead_letters.record_unreadable(
                connection,
                self.consumer,
                message.topic,
                message.partition,
                message.offset,
                message.value or b"",
                type(error).__name__,
                f"{error}.",
            )
        logger.error(
            "event_unreadable",
            consumer=self.consumer,
            topic=message.topic,
            partition=message.partition,
            offset=message.offset,
        )
        return "dead"
