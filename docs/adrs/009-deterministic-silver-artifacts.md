# ADR-009: Deterministic Silver artifacts and configuration-scoped quarantine

Status: Accepted

ADR-007 and ADR-008 are reserved for the lexical-search and embedding-model
decisions planned for later milestones.

## Context

M2 must keep every Silver record traceable to one Bronze version and parser
version, make reprocessing idempotent, and never let a parser or validation
change silently reinterpret earlier results.

## Decision

- A normalization fingerprint is the SHA-256 of canonical JSON covering the
  Silver schema version, normalizer version, parser `name@version`, and every
  validation rule with its parameters. Library versions are not included;
  instead, a parser's version is bumped whenever its output changes, and
  golden-file tests guard against unversioned changes.
- `normalization_id` and `quarantine_id` are UUIDv5 values derived from the
  version ID and fingerprint. PostgreSQL enforces one record of each per
  `(version, fingerprint)`.
- The Silver artifact excludes run IDs and timestamps, making it a pure function
  of Bronze bytes and configuration. Run-specific metadata lives in PostgreSQL.
- A quarantine decision is final for its configuration. Remediation is an
  explicit reprocess under a different configuration.
- Normalized text lives only in the Silver artifact, not in PostgreSQL.

## Consequences

Repeated requests skip all reads and writes. Changing a parser or rule produces
parallel records instead of overwriting history. Orphaned artifacts from failed
commits are byte-identical on retry and can be adopted safely. Changing any rule
parameter changes every fingerprint, so rule sets should evolve deliberately.
Reading Silver text requires object storage; the PostgreSQL row records its
digest so the read can be verified.
