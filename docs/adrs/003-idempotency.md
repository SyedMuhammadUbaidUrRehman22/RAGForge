# ADR-003: Content and configuration fingerprints

Status: Accepted

## Decision

SHA-256 of original bytes provides content idempotency. Derived stages include
their versioned configuration in deterministic fingerprints.

## Consequences

Identical work is skipped, while parser, chunker, schema, or model changes can
produce parallel outputs without overwriting history.
