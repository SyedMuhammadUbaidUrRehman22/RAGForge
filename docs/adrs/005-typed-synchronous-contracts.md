# ADR-005: Typed contracts before events

Status: Accepted

## Decision

Pipeline stages exchange Pydantic contracts and initially call each other
synchronously. The contracts remain independent of API, storage, and workflow
frameworks.

## Consequences

The local path is simple to test. Events and orchestration can later wrap the
same domain services without creating a second processing model.
