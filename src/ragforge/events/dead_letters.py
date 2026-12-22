"""Dead letters: events a consumer gave up on, kept in PostgreSQL until someone decides.

A dead letter holds the original message, its position, every failure detail, and the
failed run, so it can be diagnosed after the broker has deleted the message. Replaying
one enqueues a copy of the event, with a new ID and the old one as its cause, on the
retry topic of the consumer that failed; other consumers of the event are not repeated.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid5

import structlog
from pydantic import BaseModel, Field, JsonValue
from sqlalchemy import Connection, Engine, text

from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.domain.events import EventDeadLetteredV1, EventEnvelope, EventType
from ragforge.domain.identity import DEAD_LETTER_NAMESPACE
from ragforge.events.outbox import emit, enqueue

DeadLetterStatus = Literal["open", "replayed", "discarded"]
MAX_LIMIT = 500
logger = structlog.get_logger()

_COLUMNS = (
    "dead_letter_id, consumer, status, event_id, event_type, document_id, correlation_id, run_id, "
    "topic, partition, message_offset, octet_length(message) AS message_bytes, envelope, attempts, "
    "error_type, error_message, first_failed_at, last_failed_at, replay_event_id, note, "
    "created_at, resolved_at"
)


class DeadLetter(BaseModel):
    dead_letter_id: UUID
    consumer: str
    status: DeadLetterStatus
    event_id: UUID | None = None
    event_type: str | None = None
    document_id: UUID | None = None
    correlation_id: UUID | None = None
    run_id: UUID | None = None
    """The run that failed or was cut short, whose attempts `GET /pipeline/runs/{run_id}` lists."""
    topic: str
    partition: int
    message_offset: int
    message_bytes: int
    envelope: dict[str, JsonValue] | None = None
    """None when the message was not a readable event; such a letter cannot be replayed."""
    attempts: int = Field(ge=1)
    error_type: str
    error_message: str
    first_failed_at: datetime
    last_failed_at: datetime
    replay_event_id: UUID | None = None
    note: str | None = None
    created_at: datetime
    resolved_at: datetime | None = None


class DeadLetterFilter(BaseModel):
    """Every given field must match; an empty filter matches every dead letter."""

    ids: list[UUID] | None = None
    consumer: str | None = None
    event_type: str | None = None
    error_type: str | None = None
    document_id: UUID | None = None
    correlation_id: UUID | None = None


class EventStatus(BaseModel):
    """What the event path still has to do."""

    outbox_pending: int = Field(description="Due events the relay has not published")
    outbox_scheduled: int = Field(description="Retries whose delay has not passed")
    deliveries: dict[str, dict[str, int]] = Field(description="Deliveries by consumer and status")
    open_dead_letters: int


def record(
    connection: Connection,
    consumer: str,
    topic: str,
    partition: int,
    offset: int,
    event: EventEnvelope,
    message: bytes,
) -> UUID:
    """Keep an event its delivery row has just marked dead, and announce it."""

    dead_letter = uuid5(event.event_id, f"dead-letter:{consumer}")
    row = connection.execute(
        text(
            "INSERT INTO dead_letters (dead_letter_id, consumer, event_id, event_type, "
            "document_id, correlation_id, run_id, topic, partition, message_offset, message, "
            "envelope, attempts, error_type, error_message, first_failed_at, last_failed_at) "
            "SELECT :id, consumer, event_id, event_type, document_id, correlation_id, "
            "(SELECT r.run_id FROM pipeline_runs r WHERE r.document_id = d.document_id "
            " AND r.stage = d.consumer AND r.correlation_id = d.correlation_id "
            " AND r.status <> 'succeeded' ORDER BY r.started_at DESC LIMIT 1), "
            ":topic, :partition, :offset, :message, CAST(:envelope AS jsonb), attempt, "
            "error_type, error_message, first_failed_at, last_failed_at "
            "FROM event_deliveries d WHERE consumer = :consumer AND event_id = :event "
            "ON CONFLICT (dead_letter_id) DO NOTHING "
            "RETURNING attempts, error_type, error_message"
        ),
        {
            "id": dead_letter,
            "consumer": consumer,
            "event": event.event_id,
            "topic": topic,
            "partition": partition,
            "offset": offset,
            "message": message,
            "envelope": event.dump().decode(),
        },
    ).first()
    if row is not None:
        emit(
            connection,
            EventType.EVENT_DEAD_LETTERED,
            EventDeadLetteredV1(
                dead_letter_id=dead_letter,
                consumer=consumer,
                event_id=event.event_id,
                event_type=event.event_type,
                attempts=row[0],
                error_type=row[1],
                error_message=row[2],
            ),
            source_id=dead_letter,
            document_id=event.aggregate_id,
            correlation_id=event.correlation_id,
        )
    return dead_letter


def record_unreadable(
    connection: Connection,
    consumer: str,
    topic: str,
    partition: int,
    offset: int,
    message: bytes,
    error_type: str,
    error_message: str,
) -> UUID:
    """Keep a message that is not an event. Its position and bytes are its identity."""

    position = f"{consumer}:{topic}:{partition}:{offset}:"
    dead_letter = uuid5(DEAD_LETTER_NAMESPACE, position + message.hex())
    connection.execute(
        text(
            "INSERT INTO dead_letters (dead_letter_id, consumer, topic, partition, "
            "message_offset, message, attempts, error_type, error_message, first_failed_at, "
            "last_failed_at) VALUES (:id, :consumer, :topic, :partition, :offset, :message, 1, "
            ":error_type, :error_message, now(), now()) ON CONFLICT (dead_letter_id) DO NOTHING"
        ),
        {
            "id": dead_letter,
            "consumer": consumer,
            "topic": topic,
            "partition": partition,
            "offset": offset,
            "message": message,
            "error_type": error_type,
            "error_message": error_message,
        },
    )
    return dead_letter


class DeadLetterQueue:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def list(
        self,
        where: DeadLetterFilter | None = None,
        status: DeadLetterStatus | None = "open",
        limit: int = 100,
    ) -> list[DeadLetter]:
        """Matching dead letters, oldest first; `status=None` includes resolved ones."""

        condition, parameters = _condition(where or DeadLetterFilter(), status)
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(
                    f"SELECT {_COLUMNS} FROM dead_letters WHERE {condition} "
                    "ORDER BY created_at, dead_letter_id LIMIT :limit"
                ),
                {**parameters, "limit": limit},
            ).mappings()
            return [DeadLetter.model_validate(dict(row)) for row in rows]

    def get(self, dead_letter: UUID) -> DeadLetter:
        found = self.list(DeadLetterFilter(ids=[dead_letter]), status=None)
        if not found:
            raise NotFoundError("Dead letter", dead_letter)
        return found[0]

    def replay(self, dead_letter: UUID, note: str | None = None) -> DeadLetter:
        """Replay one dead letter; ConflictError when it is resolved or unreadable."""

        with self.engine.begin() as connection:
            row = connection.execute(
                text(
                    "SELECT status, consumer, envelope FROM dead_letters "
                    "WHERE dead_letter_id = :id FOR UPDATE"
                ),
                {"id": dead_letter},
            ).first()
            if row is None:
                raise NotFoundError("Dead letter", dead_letter)
            status, consumer, envelope = row
            if status != "open":
                raise ConflictError(f"dead letter {dead_letter} is already {status}")
            if envelope is None:
                raise ConflictError(
                    f"dead letter {dead_letter} is not a readable event; fix its producer, "
                    "then discard it"
                )
            self._replay(connection, dead_letter, consumer, envelope, note)
        logger.info("dead_letter_replayed", dead_letter_id=str(dead_letter), consumer=consumer)
        return self.get(dead_letter)

    def replay_matching(
        self, where: DeadLetterFilter, limit: int = 100, note: str | None = None
    ) -> Sequence[UUID]:
        """Replay up to `limit` open, readable dead letters, oldest first, atomically."""

        condition, parameters = _condition(where, "open")
        with self.engine.begin() as connection:
            rows = connection.execute(
                text(
                    f"SELECT dead_letter_id, consumer, envelope FROM dead_letters "
                    f"WHERE {condition} AND envelope IS NOT NULL "
                    "ORDER BY created_at, dead_letter_id LIMIT :limit FOR UPDATE SKIP LOCKED"
                ),
                {**parameters, "limit": limit},
            ).all()
            for dead_letter, consumer, envelope in rows:
                self._replay(connection, dead_letter, consumer, envelope, note)
        logger.info("dead_letters_replayed", count=len(rows))
        return [row[0] for row in rows]

    def discard(self, dead_letter: UUID, note: str) -> DeadLetter:
        """Close a dead letter without replaying it, keeping it and the reason."""

        if not note.strip():
            raise ValueError("say why the dead letter is discarded")
        with self.engine.begin() as connection:
            changed = connection.execute(
                text(
                    "UPDATE dead_letters SET status = 'discarded', note = :note, "
                    "resolved_at = now() WHERE dead_letter_id = :id AND status = 'open' RETURNING 1"
                ),
                {"id": dead_letter, "note": note},
            ).first()
        found = self.get(dead_letter)
        if changed is None:
            raise ConflictError(f"dead letter {dead_letter} is already {found.status}")
        logger.info("dead_letter_discarded", dead_letter_id=str(dead_letter))
        return found

    def status(self) -> EventStatus:
        with self.engine.connect() as connection:
            pending, scheduled = connection.execute(
                text(
                    "SELECT count(*) FILTER (WHERE available_at <= now()), "
                    "count(*) FILTER (WHERE available_at > now()) "
                    "FROM event_outbox WHERE published_at IS NULL"
                )
            ).one()
            deliveries: dict[str, dict[str, int]] = {}
            for consumer, status, count in connection.execute(
                text("SELECT consumer, status, count(*) FROM event_deliveries GROUP BY 1, 2")
            ):
                deliveries.setdefault(consumer, {})[status] = count
            dead = connection.scalar(
                text("SELECT count(*) FROM dead_letters WHERE status = 'open'")
            )
        return EventStatus(
            outbox_pending=pending,
            outbox_scheduled=scheduled,
            deliveries=deliveries,
            open_dead_letters=dead or 0,
        )

    @staticmethod
    def _replay(
        connection: Connection,
        dead_letter: UUID,
        consumer: str,
        envelope: dict[str, JsonValue],
        note: str | None,
    ) -> None:
        original = EventEnvelope.model_validate(envelope)
        replayed = original.model_copy(
            update={
                "event_id": uuid5(dead_letter, "replay"),
                "causation_id": original.event_id,
            }
        )
        enqueue(connection, replayed, topic=f"retry.{consumer}")
        connection.execute(
            text(
                "UPDATE dead_letters SET status = 'replayed', replay_event_id = :event, "
                "note = :note, resolved_at = now() WHERE dead_letter_id = :id"
            ),
            {"id": dead_letter, "event": replayed.event_id, "note": note},
        )


def _condition(
    where: DeadLetterFilter, status: DeadLetterStatus | None
) -> tuple[str, dict[str, object]]:
    # Only fixed column names are interpolated; every value is a bound parameter.
    parameters: dict[str, object] = {}
    clauses = ["TRUE"]
    if where.ids is not None:
        clauses.append("dead_letter_id = ANY(CAST(:ids AS uuid[]))")
        parameters["ids"] = where.ids
    for column in ("consumer", "event_type", "error_type", "document_id", "correlation_id"):
        if (value := getattr(where, column)) is not None:
            clauses.append(f"{column} = :{column}")
            parameters[column] = value
    if status is not None:
        clauses.append("status = :status")
        parameters["status"] = status
    return " AND ".join(clauses), parameters
