# ADR-002: Stable documents and immutable versions

Status: Accepted

## Decision

A UUIDv5 `document_id` identifies a canonical source URI. A UUIDv5 `version_id`
identifies one content SHA-256 beneath that document. Versions are immutable.

## Consequences

Source identity survives content changes, while every output can point to the
exact bytes that produced it.
