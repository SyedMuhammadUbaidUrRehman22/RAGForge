"""Transactional outbox: events commit with the change they describe, then get published.

`enqueue` writes an event inside the caller's transaction, so the metadata and the event
are both durable or neither is. `OutboxRelay` publishes committed rows and marks them
published only after the broker acknowledged them. A crash in between publishes them
again under the same event ID, which consumers recognise: delivery is at least once.

Services write events only when `RAGFORGE_EVENTS_ENABLED` is true. Without a relay the
outbox would only grow, so batch-only deployments leave it off.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid5

from sqlalchemy import Connection, Engine, text

from ragforge.domain.contracts import Contract
from ragforge.domain.events import EVENT_SPECS, EventEnvelope, EventType, make_event

_CAUSATION: ContextVar[UUID | None] = ContextVar("ragforge_causation", default=None)
# One relay publishes at a time, so a document's events reach its partition in outbox order.
# The key includes the schema because advisory locks are shared by the whole database.
_RELAY_LOCK = (
    "SELECT pg_try_advisory_xact_lock("
    "hashtextextended('ragforge.event_outbox:' || current_schema(), 0))"
)


@contextmanager
def caused_by(event: UUID) -> Iterator[None]:
    """Record `event` as the cause of every event enqueued inside the block."""

    token = _CAUSATION.set(event)
    try:
        yield
    finally:
        _CAUSATION.reset(token)


@dataclass(frozen=True)
class OutboxMessage:
    outbox_id: int
    topic: str
    document_id: UUID
    attempt: int
    envelope: EventEnvelope


def enqueue(
    connection: Connection,
    event: EventEnvelope,
    *,
    topic: str | None = None,
    message_key: str | None = None,
    attempt: int = 1,
    delay_seconds: float = 0.0,
) -> bool:
    """Add an event to the outbox in the caller's transaction; False when already there.

    A retry passes its own `topic`, `message_key`, and `attempt`, because it republishes
    an event ID the outbox has already seen. It stays unpublished for `delay_seconds`.
    """

    inserted = connection.execute(
        text(
            "INSERT INTO event_outbox (message_key, event_id, topic, document_id, attempt, "
            "envelope, available_at) VALUES (:key, :event, :topic, :document, :attempt, "
            "CAST(:envelope AS jsonb), now() + make_interval(secs => :delay)) "
            "ON CONFLICT (message_key) DO NOTHING RETURNING outbox_id"
        ),
        {
            "key": message_key or str(event.event_id),
            "event": event.event_id,
            "topic": topic or EVENT_SPECS[EventType(event.event_type)].topic,
            "document": event.aggregate_id,
            "attempt": attempt,
            "envelope": event.dump().decode(),
            "delay": delay_seconds,
        },
    ).first()
    return inserted is not None


def emit(
    connection: Connection,
    event_type: EventType,
    body: Contract,
    *,
    source_id: UUID,
    document_id: UUID,
    correlation_id: UUID,
) -> UUID:
    """Enqueue a new event caused by the event being handled, if any.

    `source_id` names what produced the event (a run, a handled event, a dead letter).
    The event ID derives from it, so producing the event twice enqueues it once.
    """

    event = make_event(
        event_type,
        body,
        event_id=uuid5(source_id, f"event:{event_type.value}"),
        document_id=document_id,
        correlation_id=correlation_id,
        causation_id=_CAUSATION.get(),
        occurred_at=datetime.now(UTC),
    )
    enqueue(connection, event)
    return event.event_id


Publish = Callable[[Sequence[OutboxMessage]], None]
"""Returns once the broker has acknowledged every message; raises otherwise."""


class OutboxRelay:
    """Publishes committed outbox rows in order. Any number may run; one is active."""

    def __init__(self, engine: Engine, publish: Publish, batch_size: int = 200) -> None:
        self.engine = engine
        self.publish = publish
        self.batch_size = batch_size

    def drain_once(self) -> int:
        """Publish one batch; 0 when nothing is due or another relay is active."""

        with self.engine.begin() as connection:
            if not connection.scalar(text(_RELAY_LOCK)):
                return 0
            rows = connection.execute(
                text(
                    "SELECT outbox_id, topic, document_id, attempt, envelope FROM event_outbox "
                    "WHERE published_at IS NULL AND available_at <= now() "
                    "ORDER BY outbox_id LIMIT :limit"
                ),
                {"limit": self.batch_size},
            ).all()
            if not rows:
                return 0
            self.publish([_message(row) for row in rows])
            connection.execute(
                text(
                    "UPDATE event_outbox SET published_at = clock_timestamp() "
                    "WHERE outbox_id = ANY(:ids)"
                ),
                {"ids": [row[0] for row in rows]},
            )
            return len(rows)

    def purge(self, retention_seconds: float) -> int:
        """Delete published events and finished deliveries older than the retention.

        Retention must exceed the topics' retention: a message redelivered after its
        delivery row is gone is handled again, which checkpoints make harmless but not free.
        Dead letters are kept.
        """

        deleted = 0
        with self.engine.begin() as connection:
            for statement in (
                "DELETE FROM event_outbox WHERE published_at < now() - make_interval(secs => :age)",
                "DELETE FROM event_deliveries WHERE status IN ('processed', 'dead') "
                "AND updated_at < now() - make_interval(secs => :age)",
            ):
                deleted += connection.execute(text(statement), {"age": retention_seconds}).rowcount
        return deleted


def _message(row: Any) -> OutboxMessage:
    outbox_id, topic, document_id, attempt, envelope = row
    return OutboxMessage(
        outbox_id, topic, document_id, attempt, EventEnvelope.model_validate(envelope)
    )
