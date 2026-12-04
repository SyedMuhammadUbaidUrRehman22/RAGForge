# ADR-010: Versioned chunk sets stored in PostgreSQL

Status: Accepted

## Context

M3 must make chunking deterministic and traceable, keep old chunk sets when a
configuration changes, and let later stages (embeddings in M4, lexical retrieval
in M5) consume chunks efficiently. Two facts shape the design:

- One document version can have several Silver artifacts, one per parser
  configuration, with different text. The M0 rule
  `chunk_id = UUIDv5(version_id, fingerprint + index)` would give chunks of
  different texts the same ID.
- ADR-001 keeps large bytes in object storage. Chunks, however, are bounded
  records that later stages read one by one, and PostgreSQL full-text search is
  the planned first lexical engine.

## Decision

- A chunk set is all chunks of one Silver artifact (`normalization_id`) under
  one chunking configuration. `chunk_set_id = UUIDv5(normalization_id,
  "chunking:" + fingerprint)` and `chunk_id = UUIDv5(chunk_set_id, "chunk:" +
  index)`. PostgreSQL enforces one set per `(normalization, fingerprint)`.
- The chunking fingerprint is the SHA-256 of canonical JSON covering the chunk
  schema version, chunker `name@version`, tokenizer `name@version`, chunk size,
  overlap, and every validation rule with its parameters. Each configuration is
  recorded once in `chunking_configurations`, the configuration registry.
- A chunk's text is an exact slice of the Silver text: `text ==
  silver.text[start_offset:end_offset]` in code points, enforced in PostgreSQL by
  `length(text) = end_offset - start_offset`. Composite foreign keys make every
  chunk belong to its set's version and every set to its normalization's version.
- Chunk text is stored in PostgreSQL with a per-chunk SHA-256; the chunk set
  stores the count, total tokens, and a SHA-256 of the canonical chunk list. The
  Silver artifact remains the authoritative full text. A lineage edge links each
  `normalized_document` to its `chunk_set`; chunks belong to the set by foreign key
  rather than by thousands of edges.
- Chunking rejections are quarantined per `(normalization, stage, fingerprint)`.
  `quarantine_records.normalization_id` records the input, and the uniqueness
  constraint now treats it as part of the scope (`NULLS NOT DISTINCT`).
- Token counts come from a versioned, dependency-free tokenizer (`words@1`)
  rather than a model tokenizer; a model-aligned tokenizer is a new tokenizer
  version and therefore a new configuration.

## Consequences

Repeated requests skip all reads and writes. A new chunker, tokenizer, size,
overlap, or rule creates a parallel chunk set and never touches existing ones.
Chunks are queryable and indexable where retrieval needs them, at the cost of
storing text twice (Silver and Gold, plus overlap). Because a chunk set is a
pure function of a Silver artifact and its configuration, it can be rebuilt
and its digest compared. Analytical copies move to Iceberg in M9; PostgreSQL
stays the transactional source for chunk identity and lineage.

Changing sentence detection or packing changes outputs, so it requires a chunker
version bump; golden files enforce this. Token counts approximate, but do not
equal, an embedding model's subword counts; M4 must validate chunk lengths
against the selected model.
