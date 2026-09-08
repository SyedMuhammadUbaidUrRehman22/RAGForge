# ADR-001: Authoritative storage boundaries

Status: Accepted

## Decision

PostgreSQL is the control-plane source of truth. MinIO stores immutable original
and derived artifacts. Qdrant is a rebuildable retrieval index.

## Consequences

Lifecycle changes are transactional in PostgreSQL, large bytes stay out of the
database, and loss of Qdrant does not mean loss of authoritative data.
