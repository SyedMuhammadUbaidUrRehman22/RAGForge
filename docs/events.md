# Event-driven processing (M8)

M8 adds a second way to drive the pipeline. Ingestion and every stage announce what
they finished, and one consumer per stage reacts by running its stage. The consumers
call the same `DocumentPipeline` that the CLI, the API, and Dagster call, so both paths
produce the same records ([ADR-016](adrs/016-transactional-outbox.md)).

Events are off by default. The batch path does not need them, or a broker.

## Running it

```powershell
uv sync --extra dev --extra documents --extra orchestration --extra observability --extra streaming --locked
docker compose --profile streaming up -d --wait
uv run alembic upgrade head
$env:RAGFORGE_EVENTS_ENABLED = "true"
uv run ragforge events relay
```

Then, in other terminals with the same variable set:

```powershell
uv run ragforge events work
uv run uvicorn ragforge.api.app:app --host 127.0.0.1 --port 8000
```

Upload a document. `ragforge status <document-uuid>` shows its stages complete
without a further command. Ctrl-C stops a relay or a worker after the event in progress.

Set `RAGFORGE_EVENTS_ENABLED=true` for **every** process that ingests or processes
documents: the API, CLI commands, Dagster, and workers. A process without it changes
documents without announcing them, and nothing continues the work.

`ragforge events work --stage embedding --stage indexing` runs only those consumers.
To scale a stage, start more workers, up to one per partition of its topic.

## How an event travels

```mermaid
flowchart LR
    Service[Ingestion or stage] -->|one transaction| PG[(PostgreSQL: result + event_outbox)]
    PG --> Relay[Relay]
    Relay -->|acknowledged, then marked published| Topic[[Redpanda topic]]
    Topic --> Consumer[Stage consumer]
    Consumer -->|run_stage for the current version| Service
    Consumer -->|outcome| Inbox[(event_deliveries)]
    Consumer -->|transient failure: delayed copy| PG
    Consumer -->|gave up| DLQ[(dead_letters)]
    DLQ -->|replay| PG
```

1. A stage commits its result, its finished run, and its event in one transaction.
   There is no moment at which one exists without the other.
2. The relay publishes due outbox rows in order and marks them published after the
   broker acknowledged them. Any number of relays may run; an advisory lock lets one
   publish at a time.
3. A consumer claims the event in `event_deliveries`, runs its stage, records the
   outcome, and only then commits the offset.

## Topics and events

Topic names carry the prefix `RAGFORGE_EVENTS_TOPIC_PREFIX` (default `ragforge`), for
example `ragforge.documents.raw`. The message key is the document ID, so one
document's events stay in one partition of each topic.

| Topic | Event types | Consumer |
| --- | --- | --- |
| `documents.raw` | `document.ingested`, `document.deleted` | `normalization` |
| `documents.normalized` | `document.normalized` | `chunking` |
| `documents.chunked` | `document.chunked` | `lexical_indexing`, `embedding` |
| `embeddings.completed` | `embedding.completed` | `indexing` |
| `documents.indexed` | `document.lexically_indexed`, `document.indexed` | none here; for downstream systems |
| `documents.failed` | `document.quarantined`, `event.dead_lettered` | none here; for downstream systems |
| `retry.<consumer>` | copies of the event that consumer failed, or replays | that consumer only |

`document.ingested` is written when the current version changes or a deleted
document becomes active again. Ingesting unchanged content announces nothing.
`document.deleted` needs no consumer: retrieval reads only active documents, and
reconciliation purges the points.

The blueprint also lists `embeddings.requested`. It is omitted: `document.chunked`
already says that embedding is due, and a request topic would add a hop with no
decision in it.

Topics are created when a relay or worker starts, or with `ragforge events topics`.
Existing topics are never changed. They use the broker's default retention, which is
7 days in Redpanda.

## Envelope

```json
{
  "envelope_version": 1,
  "event_id": "…",
  "event_type": "document.chunked",
  "schema_version": 1,
  "aggregate_type": "document",
  "aggregate_id": "…",
  "correlation_id": "…",
  "causation_id": "…",
  "occurred_at": "2026-12-22T09:44:33Z",
  "payload": {
    "stage": "chunking",
    "version_id": "…",
    "input_id": "…",
    "output_id": "…",
    "run_id": "…"
  }
}
```

| Field | Meaning |
| --- | --- |
| `event_id` | Derived from what produced the event (`uuid5(run, type)`), so producing it twice gives one event |
| `aggregate_id` | The document |
| `correlation_id` | The correlation ID of the work, which is also its trace ID ([observability.md](observability.md)) |
| `causation_id` | The event whose handling caused this one; null when a request or command did |
| `schema_version` | Version of this event type's payload |

Payload models are in `ragforge.domain.events`. A payload carries
identifiers and metadata such as the source URI, never document text.

**Changing a contract.** Within a version, fields are only added, and readers ignore
fields they do not know. Any other change is a new payload version registered beside
the old one in `EVENT_SPECS`. Deploy readers first. A reader that meets a version it
does not support dead-letters the event, and the event can be replayed after the
upgrade. `tests/fixtures/events/` freezes every published version; a change to one
fails `test_published_schemas_are_frozen`.

## Delivery guarantees

Delivery is at least once. Durable outputs are not duplicated, because of three
independent layers:

| Situation | What happens |
| --- | --- |
| The relay dies after sending, before marking | The same event ID is published again and dropped by `event_deliveries` |
| The consumer dies before the outcome is recorded | The group redelivers the event. The stage resumes from its checkpoint, and output IDs are deterministic |
| The consumer dies after the outcome, before the offset commit | The redelivered event is dropped as a duplicate |
| A duplicate event arrives | Dropped |
| Events arrive out of order | The consumer never applies an event's contents. It runs its stage for the document's **current** version, so a stale event finds the work done, or not yet due, and changes nothing |
| An old version becomes current again | A consumer that finds its own stage done continues the chain if a later stage is still pending |
| A batch run or Dagster did the work first | Checkpoints report `unchanged`; nothing is repeated, and no event is echoed downstream |
| The broker is down | Ingestion and stages keep working. Events wait in the outbox, and the relay reconnects with backoff |
| PostgreSQL is down | A consumer keeps the message and retries until it can record an outcome. It never skips |

A run cut short by a kill stays `running` in `pipeline_runs`, as in every other path.
Reconciliation marks it failed after `RAGFORGE_ABANDONED_RUN_SECONDS`.

## Retries

A stage first retries transient storage errors itself, inside its run. If that is
exhausted, the consumer records the failure and, in the same transaction, writes a
delayed copy of the event to its own retry topic through the outbox. The partition is
not blocked while the delay passes.

- The delay is `RAGFORGE_EVENTS_RETRY_BACKOFF_SECONDS` (10 s), doubling to at most
  `RAGFORGE_EVENTS_RETRY_MAX_SECONDS` (900 s).
- After `RAGFORGE_EVENTS_MAX_ATTEMPTS` (5) deliveries the event becomes a dead letter.
- An error that no retry can change (a bug, an integrity error, an unreadable or
  unsupported event) becomes a dead letter at once.
- **Poison messages.** An event may crash its consumer rather than raise an error. Each
  redelivery of an attempt that never finished counts as an interruption, and after
  `RAGFORGE_EVENTS_MAX_INTERRUPTIONS` (3) the event is dead-lettered as
  `ConsumerInterrupted` without being handled again. A database outage does not count.

A document rejected by validation is not a failure. It is quarantined, announced as
`document.quarantined`, and its event counts as processed.

## Dead letters

A row in `dead_letters` keeps the original message bytes, the envelope, topic, partition,
offset, consumer, attempts, error type and message, first and last failure times, and the
ID of the failed run. It is never deleted, and does not depend on the broker's retention.

```powershell
uv run ragforge events status
uv run ragforge events dead-letters
uv run ragforge events dead-letters --consumer embedding --error-type ArtifactIntegrityError
uv run ragforge events replay <dead-letter-uuid> --note "restored the Silver object"
uv run ragforge events replay --consumer embedding --limit 50
uv run ragforge events replay --all
uv run ragforge events discard <dead-letter-uuid> --note "document was deleted"
```

A replay enqueues a copy of the event with a new ID and the original as its
`causation_id`, on the retry topic of the consumer that failed. Other consumers of the
event are not repeated. A letter can be replayed once; if the copy fails too, it becomes
a new dead letter.

A message that is not a readable event has no envelope and cannot be replayed. Fix its
producer, then discard it with a note.

| API | Purpose |
| --- | --- |
| `GET /events/status` | outbox, delivery, and dead-letter counts |
| `GET /events/dead-letters` | list; filter by `status`, `consumer`, `event_type`, `error_type`, `document_id`, `correlation_id` |
| `GET /events/dead-letters/{id}` | one dead letter |
| `POST /events/dead-letters/replay` | body `{"where": {"consumer": "embedding"}, "limit": 100, "note": "…"}`; `{"where": {}}` matches every open letter |
| `POST /events/dead-letters/{id}/replay` | replay one; 409 when it is resolved or unreadable |
| `POST /events/dead-letters/{id}/discard` | body `{"note": "…"}` |

The [event delivery runbook](runbooks/event-delivery.md) covers diagnosis.

## Events or the Dagster sensor

Both react to a new document. They are safe together, because the second to arrive
finds the work done, but running both wastes checks. Choose one to drive new
documents. Backfills, reconciliation, and scheduled evaluation stay with Dagster or the
CLI in either case.

A document ingested while events were off has no event. Process it with
`ragforge backfill`.

## Settings

| Variable | Default | Effect |
| --- | --- | --- |
| `RAGFORGE_EVENTS_ENABLED` | `false` | write events to the outbox |
| `RAGFORGE_KAFKA_BOOTSTRAP_SERVERS` | `localhost:19092` | brokers |
| `RAGFORGE_EVENTS_TOPIC_PREFIX` | `ragforge` | prefix of topics and consumer groups |
| `RAGFORGE_EVENTS_PARTITIONS` | `6` | partitions of a topic when it is created |
| `RAGFORGE_EVENTS_REPLICATION_FACTOR` | `1` | replicas of a topic when it is created |
| `RAGFORGE_EVENTS_MAX_ATTEMPTS` | `5` | deliveries of a transiently failing event |
| `RAGFORGE_EVENTS_RETRY_BACKOFF_SECONDS` | `10` | first retry delay |
| `RAGFORGE_EVENTS_RETRY_MAX_SECONDS` | `900` | longest retry delay |
| `RAGFORGE_EVENTS_MAX_INTERRUPTIONS` | `3` | unfinished handlings before an event counts as poison |
| `RAGFORGE_EVENTS_MAX_HANDLING_SECONDS` | `1800` | a consumer busy for longer loses its partitions; keep it above the longest stage |
| `RAGFORGE_EVENTS_RELAY_POLL_SECONDS` | `0.5` | relay polling interval when the outbox is empty |
| `RAGFORGE_EVENTS_RETENTION_SECONDS` | `1209600` | how long published rows and finished deliveries are kept; keep it above the topics' retention |

## Tests

`tests/integration/test_event_processing.py` runs the relay and consumers against an
in-memory bus, so it needs no broker. `tests/integration/test_streaming.py` kills real
consumer processes against a real broker, at two points: before the embedding result
commits, and after it commits but before the event's outcome is recorded. It is
skipped unless `RAGFORGE_TEST_KAFKA_BOOTSTRAP` is set:

```powershell
$env:RAGFORGE_TEST_KAFKA_BOOTSTRAP = "localhost:19092"
uv run pytest tests/integration/test_streaming.py
```

## Limitations

- Consumers use the default chunking configuration and the selected embedding model,
  like backfills.
- The compose broker is one node without authentication, bound to 127.0.0.1. TLS and
  SASL are not configurable yet.
- Relay and worker processes expose no `/metrics`. The API's PostgreSQL-derived metrics
  cover the outbox, deliveries, and dead letters, but not broker-side consumer lag.
- The relay polls. An event waits up to `RAGFORGE_EVENTS_RELAY_POLL_SECONDS` per hop.
- If a rebalance moves a partition while its event is being handled, two consumers can
  run the same stage at once. The outputs are the same rows; the cost is repeated
  compute, and one interruption is counted.
- aiokafka logs its own messages as plain text, not JSON.
