# ADR-016: Publish through a transactional outbox and consume idempotently

Status: Accepted

## Context

Until M8, a new document waited for a command, a schedule, or the Dagster sensor.
Event-driven processing removes the wait, but a broker adds ways to go wrong:

- A stage writes to PostgreSQL and would publish to Redpanda. No transaction spans
  both, so a crash in between loses the event or announces work that was rolled back.
- Brokers deliver at least once, and consumer groups redeliver after a crash or a
  rebalance. Retries and separate topics break ordering.
- Some events fail for a while, some always, and some kill their consumer.
- Stages, checkpoints, and deterministic identities already exist (ADR-003, ADR-013).
  A second implementation for events would drift from the first.

## Decision

- **Outbox.** `succeed`, ingestion, and deletion write their event to `event_outbox` in
  the transaction that makes it true. A relay publishes committed rows and marks them
  after the broker acknowledged them. One relay is active at a time, under an advisory
  lock, so a document's events leave in order.
- **Events are signals, not state.** A consumer does not apply an event's contents. It
  calls `DocumentPipeline.run_stage` for the document's current version. Order therefore
  does not matter: a stale event finds its work done, or not yet due.
- **Chained stages.** There is one consumer group per stage, and each stage's completion
  event makes the next one due. A consumer that finds its stage already done announces it
  again only if a later stage is still pending.
- **Inbox.** `event_deliveries` records the outcome per consumer and event ID. The offset
  is committed after the outcome is durable. A handling that neither finished nor failed
  counts as an interruption, which bounds how often a poison event can kill a consumer.
- **Retries go through the outbox too.** The failure and the delayed copy commit together,
  on a retry topic that only the failed consumer reads.
- **Dead letters live in PostgreSQL**, not in a topic. They need selection, status, notes,
  and a lifetime longer than the broker's retention. `event.dead_lettered` is still
  published on `documents.failed` for other systems.
- **The broker is an adapter.** `events.outbox`, `events.consumer`, and
  `events.dead_letters` do not import a Kafka client. Only `events.broker` does.
- **Off by default.** Without a relay the outbox would only grow.

## Alternatives

- *Publish after commit.* Simple, but a crash loses the event, and only a scan would
  notice.
- *Change data capture (Debezium).* It removes the polling relay, but adds Kafka Connect
  and couples event contracts to table layouts.
- *Kafka transactions.* They make consume-and-produce atomic within Kafka, but not with
  PostgreSQL, where the results are.
- *One consumer for the whole pipeline.* Fewer topics, but stages could not scale or
  fail separately, and one slow embedding would hold up every parse.
- *A dead-letter topic.* Messages in a topic cannot be selected, resolved, or annotated.

## Consequences

Ingestion does not depend on the broker: during an outage events wait in PostgreSQL.
Each stage's transaction writes one more row. Each hop adds the relay's polling delay.
Two more processes must run, and forgetting `RAGFORGE_EVENTS_ENABLED` on one producer
means its documents wait for a backfill. The alerts `RagforgeOutboxNotDraining` and
`RagforgeDeadLettersOpen` cover a missing relay and abandoned events. A backlog alert
covers missing workers.

Deliveries are remembered for 14 days, longer than the topics' 7. A message redelivered
after its row is gone is handled again, which checkpoints make harmless. Migration 0009
refuses to downgrade while unpublished events or open dead letters exist.
