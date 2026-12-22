# Event delivery

## Alerts

| Alert | Severity | Fires when | Why this threshold |
| --- | --- | --- | --- |
| `RagforgeOutboxNotDraining` | warning | `ragforge_outbox_oldest_pending_seconds > 300` for 5 minutes | A running relay polls every 0.5 s. An event due for 5 minutes means no relay is publishing. Retries still waiting out their delay do not count |
| `RagforgeDeadLettersOpen` | warning | `ragforge_dead_letters_open > 0` for a consumer, for 5 minutes | Nothing resumes a dead letter by itself, so one is enough |

Both stay quiet when `RAGFORGE_EVENTS_ENABLED` is false. See [events.md](../events.md) for
how delivery works.

## What it means and who is affected

- **Outbox not draining:** documents are ingested and stages finish, but nobody is told.
  New documents stay incomplete and are not retrievable. No event is lost; they wait in
  PostgreSQL.
- **Open dead letters:** a consumer gave up on an event. That document stopped at that
  stage. Its earlier outputs are intact, and other documents continue.

If workers are down but the relay runs, neither alert fires. The events wait in
Redpanda, and `RagforgePipelineBacklogNotDraining` fires instead: see
[stalled-work.md](stalled-work.md).

## Triage

1. Get the counts. Grafana `RAGForge / Pipeline` -> "Events" shows the same numbers.

   ```powershell
   uv run ragforge events status
   curl.exe http://127.0.0.1:8000/events/status
   ```

2. **Outbox not draining.** Is `ragforge events relay` running? If it is, its log says
   why it cannot publish: look for `event_stream_interrupted` with `component=relay` and
   its `error_type`. Then check the broker and the oldest waiting events:

   ```powershell
   docker compose --profile streaming ps redpanda
   docker compose exec redpanda rpk cluster health
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT outbox_id, topic, document_id, attempt, now() - available_at AS waiting FROM event_outbox WHERE published_at IS NULL AND available_at <= now() ORDER BY outbox_id LIMIT 20"
   ```

   A relay that is running, connected, and still publishes nothing may be waiting for
   another relay's lock. One is active at a time; the active one may be hung.

3. **Dead letters.** List them, and group them by cause:

   ```powershell
   uv run ragforge events dead-letters --limit 20
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT consumer, error_type, count(*), min(created_at), max(created_at) FROM dead_letters WHERE status = 'open' GROUP BY 1, 2 ORDER BY 3 DESC"
   ```

   | `error_type` | Meaning |
   | --- | --- |
   | `ConsumerInterrupted` | the consumer died, or lost its partition, each time it handled this event. Suspect the document (memory, a parser crash) or a stage slower than `RAGFORGE_EVENTS_MAX_HANDLING_SECONDS` |
   | `EventContractError` | the message is not an event, or has a type or schema version this consumer does not know. A producer is newer than the consumer, or something else writes to the topic |
   | `ArtifactIntegrityError` | a stored object is missing or altered |
   | connection and storage errors | a dependency was down for longer than all the retries |
   | anything else | a bug or a permanent rejection by a dependency |

4. Follow one letter. Its `run_id` leads to the failed attempts, and its
   `correlation_id` without dashes is the trace ID:

   ```powershell
   curl.exe http://127.0.0.1:8000/pipeline/runs/<run_id>
   Start-Process "http://localhost:16686/trace/<32 hex characters>"
   uv run ragforge status <document-uuid>
   ```

## Remediation

- **No relay, or a hung one:** stop it and start another. Starting a second is safe.

  ```powershell
  uv run ragforge events relay
  ```

- **Broker down:** restore it. The relay and the workers reconnect by themselves.

  ```powershell
  docker compose --profile streaming up -d --wait redpanda
  ```

- **Dead letters:** fix the cause first, then replay only what it affected. A replay goes
  only to the consumer that failed. If it fails again it becomes a new dead letter.

  ```powershell
  uv run ragforge events replay <dead-letter-uuid>
  uv run ragforge events replay --consumer embedding --error-type ArtifactIntegrityError --limit 100
  ```

  - `ArtifactIntegrityError`: run `uv run ragforge reconcile --repair` first.
  - `EventContractError` for an unsupported version: upgrade the workers first.
  - `ConsumerInterrupted`: replay one letter while you watch the worker, not all of them.

- **No replay is needed** when the document was deleted, was finished by a backfill, or
  the message was never an event. Close the letter with the reason:

  ```powershell
  uv run ragforge events discard <dead-letter-uuid> --note "finished by backfill"
  ```

- **Broker data lost:** published events that no consumer had handled are gone, but the
  documents are not. `uv run ragforge backfill --all` finishes every incomplete document
  from its checkpoints.

## Verify recovery

- `uv run ragforge events status` shows `outbox_pending` near 0 and `open_dead_letters` 0.
- The alerts resolve, and "Backlog by stage" falls.
- `uv run ragforge status <document-uuid>` reports the affected documents complete.
