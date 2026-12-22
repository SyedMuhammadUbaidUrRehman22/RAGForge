"""Versioned event contracts: the envelope, each event type's payloads, and its topic.

An envelope has two versions. `envelope_version` covers the envelope's own fields;
`schema_version` covers the payload of one event type. Within a version, fields are
only ever added, and readers ignore fields they do not know. Any other change is a new
version registered beside the old one in `EVENT_SPECS`, so a reader can hold both while
producers are upgraded.

Every event is about one document: `aggregate_id` is the document ID and the partition
key, so one document's events stay in one partition.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

import orjson
from pydantic import Field, JsonValue, ValidationError

from ragforge.domain.contracts import Contract, Sha256

ENVELOPE_VERSION = 1


class EventType(StrEnum):
    DOCUMENT_INGESTED = "document.ingested"
    DOCUMENT_DELETED = "document.deleted"
    DOCUMENT_NORMALIZED = "document.normalized"
    DOCUMENT_CHUNKED = "document.chunked"
    DOCUMENT_LEXICALLY_INDEXED = "document.lexically_indexed"
    EMBEDDING_COMPLETED = "embedding.completed"
    DOCUMENT_INDEXED = "document.indexed"
    DOCUMENT_QUARANTINED = "document.quarantined"
    EVENT_DEAD_LETTERED = "event.dead_lettered"


class EventContractError(ValueError):
    """A message no retry can make readable. Its text never quotes the message."""


class DocumentIngestedV1(Contract):
    """A document's current version changed, or a deleted document was reactivated."""

    version_id: UUID
    content_sha256: Sha256
    mime_type: str
    source: str
    source_uri: str


class DocumentDeletedV1(Contract):
    version_id: UUID | None = None


class StageCompletedV1(Contract):
    """A stage's output exists. `run_id` is None when a consumer found it already done."""

    stage: str
    version_id: UUID | None = None
    input_id: str
    output_id: UUID
    run_id: UUID | None = None


class DocumentQuarantinedV1(Contract):
    stage: str
    version_id: UUID
    input_id: str
    quarantine_id: UUID
    run_id: UUID


class EventDeadLetteredV1(Contract):
    dead_letter_id: UUID
    consumer: str
    event_id: UUID
    event_type: str
    attempts: int = Field(ge=1)
    error_type: str
    error_message: str


@dataclass(frozen=True)
class EventSpec:
    topic: str
    payloads: Mapping[int, type[Contract]]


EVENT_SPECS: dict[EventType, EventSpec] = {
    EventType.DOCUMENT_INGESTED: EventSpec("documents.raw", {1: DocumentIngestedV1}),
    EventType.DOCUMENT_DELETED: EventSpec("documents.raw", {1: DocumentDeletedV1}),
    EventType.DOCUMENT_NORMALIZED: EventSpec("documents.normalized", {1: StageCompletedV1}),
    EventType.DOCUMENT_CHUNKED: EventSpec("documents.chunked", {1: StageCompletedV1}),
    EventType.DOCUMENT_LEXICALLY_INDEXED: EventSpec("documents.indexed", {1: StageCompletedV1}),
    EventType.EMBEDDING_COMPLETED: EventSpec("embeddings.completed", {1: StageCompletedV1}),
    EventType.DOCUMENT_INDEXED: EventSpec("documents.indexed", {1: StageCompletedV1}),
    EventType.DOCUMENT_QUARANTINED: EventSpec("documents.failed", {1: DocumentQuarantinedV1}),
    EventType.EVENT_DEAD_LETTERED: EventSpec("documents.failed", {1: EventDeadLetteredV1}),
}
"""Topic names are logical; the broker adapter adds `RAGFORGE_EVENTS_TOPIC_PREFIX`."""

COMPLETED_EVENTS: dict[str, EventType] = {
    "normalization": EventType.DOCUMENT_NORMALIZED,
    "chunking": EventType.DOCUMENT_CHUNKED,
    "lexical_indexing": EventType.DOCUMENT_LEXICALLY_INDEXED,
    "embedding": EventType.EMBEDDING_COMPLETED,
    "indexing": EventType.DOCUMENT_INDEXED,
}
"""The event announcing that a stage's output exists."""


class EventEnvelope(Contract):
    envelope_version: Literal[1] = 1
    event_id: UUID
    event_type: str = Field(pattern=r"^[a-z_]+(\.[a-z_]+)+$", max_length=64)
    schema_version: int = Field(ge=1)
    aggregate_type: Literal["document"] = "document"
    aggregate_id: UUID
    correlation_id: UUID
    causation_id: UUID | None = None
    """The event whose handling caused this one; None when a request or command did."""
    occurred_at: datetime
    payload: dict[str, JsonValue]

    def body(self) -> Contract:
        """The payload as its registered model; EventContractError when it has none."""

        try:
            spec = EVENT_SPECS[EventType(self.event_type)]
        except ValueError:
            raise EventContractError("unknown event type") from None
        model = spec.payloads.get(self.schema_version)
        if model is None:
            raise EventContractError(
                f"unsupported schema version {self.schema_version} of {self.event_type}"
            )
        try:
            return model.model_validate(self.payload)
        except ValidationError as error:
            raise EventContractError(
                f"invalid {self.event_type} payload: {_fields(error)}"
            ) from None

    def dump(self) -> bytes:
        return orjson.dumps(self.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS)


def make_event(
    event_type: EventType,
    body: Contract,
    *,
    event_id: UUID,
    document_id: UUID,
    correlation_id: UUID,
    causation_id: UUID | None,
    occurred_at: datetime,
) -> EventEnvelope:
    """An envelope whose schema version is the one `body`'s class is registered under."""

    versions = {model: version for version, model in EVENT_SPECS[event_type].payloads.items()}
    return EventEnvelope(
        event_id=event_id,
        event_type=event_type.value,
        schema_version=versions[type(body)],
        aggregate_id=document_id,
        correlation_id=correlation_id,
        causation_id=causation_id,
        occurred_at=occurred_at,
        payload=body.model_dump(mode="json"),
    )


def parse_envelope(value: bytes | None) -> EventEnvelope:
    """Read an envelope without judging its type or payload (see `EventEnvelope.body`)."""

    if value is None:
        raise EventContractError("message has no value")
    try:
        data: Any = orjson.loads(value)
    except orjson.JSONDecodeError:
        raise EventContractError("message is not JSON") from None
    try:
        return EventEnvelope.model_validate(data)
    except ValidationError as error:
        raise EventContractError(f"invalid event envelope: {_fields(error)}") from None


def _fields(error: ValidationError) -> str:
    # Field names only: pydantic's own message quotes the offending input.
    names = {".".join(str(part) for part in item["loc"]) or "(root)" for item in error.errors()}
    return ", ".join(sorted(names))
