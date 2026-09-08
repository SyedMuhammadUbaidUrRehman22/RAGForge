# ADR-006: Quarantine and exhausted-failure records

Status: Accepted

## Decision

Validation failures create durable quarantine records. Processing failures are
recorded on stage attempts; exhausted asynchronous retries will create durable
DLQ records when event processing is introduced.

## Consequences

Bad inputs and failed work remain visible and recoverable instead of being
dropped. M0 does not add a message broker solely to implement a premature DLQ.
