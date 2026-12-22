# M4: Incremental embeddings and vector indexing

Embedding reads one Gold chunk set, embeds its chunks with a versioned model,
validates the inputs and vectors, and either records an embedding set or
quarantines the chunk set under that configuration. Indexing then writes the
embedding set to the model's Qdrant collection. Chunk sets are only read.

```text
chunk set --verify digest--> input rules --> cache lookup --> model (missing texts only)
          --> vector rules --+--> embedding set + new vectors --> Qdrant points
                             `--> quarantine record
```

## Commands

```powershell
uv run ragforge chunk <normalization-id>          # prints chunk_set_id
uv run ragforge embed <chunk-set-id>              # the serving model, hashing@1 at first
uv run ragforge embed <chunk-set-id> --model e5-small-v2
uv run ragforge index <embedding-set-id>          # writes missing points only
uv run ragforge index <embedding-set-id> --force  # upserts every point again
uv run ragforge embedders
```

| Endpoint | Behavior |
| --- | --- |
| `POST /chunk-sets/{id}/embed` | Optional JSON `{"model"}`; returns outcome `created`, `unchanged`, or `quarantined`, the vector count, and how many vectors were new |
| `GET /chunk-sets/{id}/embedding-sets` | Embedding set records of one chunk set |
| `GET /embedding-sets/{id}` | One embedding set record |
| `GET /embedding-sets/{id}/vectors?offset=0&limit=100` | Vectors in chunk order, each verified against its SHA-256; `limit` at most 1000 |
| `POST /embedding-sets/{id}/index` | Optional JSON `{"force"}`; returns the collection and outcome |
| `GET /embedders` | Selectable models; the serving one is marked as default |
| `GET /embedding/models` | Every embedding model configuration that has been used |

Unknown chunk sets and embedding sets return 404, unknown models 422, deleted
documents 409, and an unavailable Qdrant 503.

## Models

| Model | Provider | Dimension | Input limit | Notes |
| --- | --- | ---: | ---: | --- |
| `hashing@1` (default) | `ragforge` | 384 | none | Deterministic feature hashing; no download |
| `subword-hashing@1` | `ragforge` | 768 | none | The same with discounted common words and character trigrams |
| configured, e.g. `e5-small-v2@1` | `sentence-transformers` | from its spec | from its spec | Pinned revision; needs the `ml` extra |

`hashing@1` hashes case-folded `words@1` unigrams (weight `sqrt(count)`) and
bigrams (half that) into signed buckets with BLAKE2b, then L2-normalizes. It
uses only correctly rounded IEEE operations in a fixed order, so its vectors are
bit-identical on every platform; a unit test pins the bytes of one vector. It
captures lexical overlap only. It exists so that the whole pipeline, CI
included, runs without downloading weights, and as a baseline for M5.

`subword-hashing@1` (M10) hashes content words (weight 1), pairs of neighbouring content
words (0.25), and character trigrams (0.35), and keeps common words and punctuation at 0.1,
so that text made of nothing else still has a vector. It is not named `hashing@2`, because a
selector without a version means the latest one: every deployment configured with `hashing`
would have switched to it without an evaluation.

Which model a stage or query uses when it names none is decided by the latest promotion in
PostgreSQL, and by `RAGFORGE_DEFAULT_EMBEDDING_MODEL` until there is one. See
[model-migration.md](model-migration.md).

Sentence Transformers models are declared in settings. Each needs an immutable
revision (a commit hash), its dimension, and its input limit, so the model
fingerprint is known without loading weights. The dimension is checked when the
model loads.

```text
RAGFORGE_SENTENCE_TRANSFORMER_MODELS=[{"name": "e5-small-v2", "model_name": "intfloat/e5-small-v2", "revision": "<commit>", "dimension": 384, "max_input_tokens": 512, "document_prefix": "passage: ", "query_prefix": "query: "}]
RAGFORGE_DEFAULT_EMBEDDING_MODEL=e5-small-v2
```

A model's version must be bumped whenever its vectors change for any input.

## Identity and incremental generation

```text
model fingerprint  = SHA-256(canonical JSON {model, provider, model_name, revision, dimension,
                                              distance, normalized, max_input_tokens, parameters})
model_id           = UUIDv5(embedding-model namespace, "embedding-model:" + model fingerprint)
fingerprint        = SHA-256(canonical JSON {schema_version, model, model_fingerprint,
                                              input_rules, vector_rules})
embedding_set_id   = UUIDv5(chunk_set_id, "embedding:" + fingerprint)
quarantine_id      = UUIDv5(chunk_set_id, "quarantine:embedding:" + fingerprint)
vector key         = (model_id, chunk text SHA-256)
```

Vectors are content-addressed (ADR-011). Before generating anything, the service
looks up every distinct chunk text of the set under the model and generates only
the missing ones, in batches of `RAGFORGE_EMBEDDING_BATCH_SIZE` (default 64).
Unchanged paragraphs of a new document version, the same text in another
document, and parallel chunk sets that share chunks therefore cost nothing. In
the manual run below, changing one sentence of a 15-chunk document generated one
vector.

A repeated request finds the existing embedding set and returns `unchanged`
without reading chunks. Another model or rule set creates a parallel embedding
set. The set records `vector_count`, `unique_text_count`, `new_vector_count`
(vectors it added to the cache), and `vectors_sha256`, the SHA-256 of
`[{chunk_id, vector_sha256}, ...]` in chunk order.

## Validation and quarantine

| Rule | Runs | Rejects |
| --- | --- | --- |
| `input_tokens` | Before generation | Chunks longer than the model's input limit, counted by the model's own tokenizer, prefix and special tokens included |
| `dimension` | On every vector of the set | Vectors without the model's dimension |
| `finite` | On every vector of the set | NaN, infinity, or values outside float32 |
| `norm` | On every vector of the set | Zero vectors, and vectors more than `1e-3` from unit length when the model normalizes |

`input_tokens` replaces silent truncation with a quarantine record: `words@1`
only approximates subword counts (ADR-010), so a chunk set built for one model
can be too long for another. Remediation is a smaller chunk size, a new chunk
set. Vector rules also run on reused vectors. Rules compose like the chunking
rules and are part of the fingerprint. A quarantine decision is final for its
configuration. Quarantine records carry `chunk_set_id`, and appear in
`GET /documents/{id}/quarantine`.

A model that raises an error, or returns the wrong number of vectors, fails the
run instead: that is a defect, not bad data. Connection errors and timeouts are
retried up to `RAGFORGE_EMBEDDING_MAX_ATTEMPTS` (default 3).

## Storage, transactions, and failures

Vectors are little-endian float32 `bytea` rows in `embedding_vectors`, with a
SHA-256 and norm. PostgreSQL enforces `octet_length(vector) = 4 * dimension` and
that the dimension is the model's. Registering the model and configuration,
inserting new vectors, the embedding set, its lineage edge (`chunk_set` to
`embedding_set`, transformation `embedding:<model>`), and the attempt and run
success commit in one transaction under a per-embedding-set advisory lock. A
failed commit leaves nothing behind. Concurrent sets that need the same new
vector insert it once; the set digest covers the stored vector.

Before embedding, the chunks are read in order and their count and canonical
digest are compared with the chunk set record. Every stored vector is checked
against its SHA-256 whenever it is reused, served, or indexed. A mismatch raises
`ArtifactIntegrityError` and is not retried.

## Vector index

Qdrant is a rebuildable index (§16 of the blueprint). Each model has its own
collection, `<prefix>_<name>-<version>_<first 12 hex digits of model_id>`
(`RAGFORGE_QDRANT_COLLECTION_PREFIX`, default `ragforge`), with that model's
dimension and distance. A point's ID is its chunk ID, so a chunk has one point
per model and re-indexing overwrites rather than duplicates. Payloads hold
`chunk_id`, `chunk_index`, `chunk_set_id`, `document_id`, `version_id`,
`normalization_id`, offsets, token count, `text_sha256`, `source`, `source_uri`,
`title`, `model`, and `model_id`, with keyword indexes on the document,
version, chunk set, and source. Text stays in PostgreSQL.

Indexing counts the chunk set's points. When the collection holds all of them it
writes nothing and returns `unchanged`. Otherwise (a new set, or a lost or
rebuilt collection) it reads vectors from PostgreSQL in pages of 256, verifies
them, upserts them, and counts again. An existing collection with another
dimension or distance is an integrity error. Qdrant connection failures and 408,
429, and 5xx responses are retried up to `RAGFORGE_INDEXING_MAX_ATTEMPTS`. A
lineage edge links the embedding set to its `vector_collection`.

Metrics: `ragforge_stage_runs_total{stage="embedding"|"indexing", status}`,
`ragforge_stage_duration_seconds`, `ragforge_stage_retries_total`,
`ragforge_quarantined_total{stage="embedding", rule}`,
`ragforge_embeddings_total{model, source="generated"|"reused"}`, and
`ragforge_vector_points_indexed_total{model}`.

## Known limitations

- Sentence Transformers support is unit-tested with a fake model. Loading real
  weights was not verified, because this environment cannot reach the model hub.
- Points of deleted documents and superseded versions stay in Qdrant until a
  reconciliation pass with repair purges them ([orchestration.md](orchestration.md)).
  Embedding and indexing refuse deleted documents. Retrieval excludes them by filtering on
  the corpus's chunk sets (see [retrieval.md](retrieval.md)).
- Vectors are shared, so they are deleted only once no embedding set uses them.
  The reconciliation `garbage` check deletes the embedding sets of deleted
  documents and superseded versions after `RAGFORGE_GARBAGE_RETENTION_SECONDS`
  (7 days), then sweeps the vectors no remaining set uses
  ([orchestration.md](orchestration.md), ADR-015). A version made current after
  that is embedded again. Only texts that no retained set shares are generated.
- Semantic chunking is still deferred. With `hashing@1` it would measure lexical
  overlap, not meaning.
- Orchestration (M6) embeds with the serving or selected model only. A model migration
  (M10) embeds the corpus with another one.
