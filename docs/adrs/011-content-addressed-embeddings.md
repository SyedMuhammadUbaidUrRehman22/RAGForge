# ADR-011: Content-addressed embeddings in PostgreSQL, Qdrant as a rebuildable index

Status: Accepted

## Context

M4 must embed chunks incrementally ("never blindly regenerate everything"),
record which model produced every vector, keep old models' vectors when a model
changes, and serve vectors to Qdrant without making Qdrant the source of truth.

- Chunk IDs derive from chunk sets, so a new document version, a new parser, or
  a new chunking configuration gives unchanged text a new chunk ID. Keying
  vectors by `(chunk_id, model)`, as the 0001 `embedding_records` table did,
  would regenerate every vector after any upstream change.
- A model is more than a name: weights revision, input prefixes, dimension,
  normalization, and input limit all change vectors.
- Sentence Transformers output is not bit-reproducible across hardware, so a
  stored vector cannot be recomputed and compared; it must be kept.

## Decision

- Each embedding model configuration is a registry row in `embedding_models`,
  identified by `model_id = UUIDv5(namespace, SHA-256 of its canonical
  configuration)`. Sentence Transformers models must name an immutable revision.
- A vector is stored once per `(model_id, chunk text SHA-256)` in
  `embedding_vectors`, as little-endian float32 `bytea` with its SHA-256 and norm.
  PostgreSQL enforces the byte length and that the dimension is the model's.
- An embedding set is the vectors of one chunk set under one configuration
  (model plus validation rules): `embedding_set_id = UUIDv5(chunk_set_id,
  "embedding:" + fingerprint)`. It stores counts and a digest of
  `[(chunk_id, vector_sha256)]`; a chunk's vector is found by joining its text
  digest, so there is no row per chunk and model.
- Inputs longer than the model's limit, by the model's own tokenizer, are
  quarantined rather than truncated. Vectors must have the model's dimension, be
  finite float32 values, and be non-zero (unit length for normalizing models).
- Qdrant holds one collection per model, with point ID = chunk ID and payloads
  of identifiers and provenance. Indexing reads from PostgreSQL, verifies each
  vector digest, and is idempotent: it writes only when the chunk set's points
  are not all present.
- `hashing@1`, a deterministic feature-hashing model, is built in so that tests
  and CI run the whole pipeline without downloading weights.

## Consequences

Unchanged text is never embedded twice for a model, across versions, documents,
and chunking configurations. A new model or rule set creates parallel embedding
sets and leaves old vectors intact, which is what embedding migration (M10)
needs. Qdrant can be dropped and rebuilt from PostgreSQL. Vectors in
PostgreSQL cost about 1.5 KiB per distinct text at 384 dimensions. Analytical
copies move to Iceberg in M9. Vectors that only inactive versions use are
garbage-collected after a retention period (ADR-015). If two writers
race to insert the same new vector, the first one stored wins, and set digests
always describe the stored vector. Deleted documents' points remain in Qdrant
until reconciliation removes them (M6, ADR-013).
