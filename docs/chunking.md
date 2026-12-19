# M3: Versioned chunking

Chunking reads one Silver artifact (a `NormalizedDocument`), cuts its text with a
versioned chunker, validates the result, and either records a Gold chunk set or
quarantines the input under that configuration. Silver artifacts are only read.

```text
Silver artifact --verify SHA-256--> tokenizer --> chunker@N --> rules --+--> chunk set + chunks
                                                                       `--> quarantine record
```

## Commands

```powershell
uv run ragforge reprocess <document-id>                    # prints normalization_id
uv run ragforge chunk <normalization-id>                   # recursive@1, 256 tokens, overlap 32
uv run ragforge chunk <normalization-id> --chunker sentence --chunk-size 512 --overlap 64
uv run ragforge chunkers
uv run ragforge benchmark-chunking README.md docs tests/fixtures --chunk-size 128
```

| Endpoint | Behavior |
| --- | --- |
| `POST /normalizations/{id}/chunk` | Optional JSON `{"chunker", "chunk_size", "overlap"}`; returns outcome `created`, `unchanged`, or `quarantined` |
| `GET /normalizations/{id}/chunk-sets` | Chunk set records of one Silver artifact |
| `GET /chunk-sets/{chunk_set_id}` | One chunk set record |
| `GET /chunk-sets/{chunk_set_id}/chunks?offset=0&limit=100` | Chunks in order; `limit` at most 1000 |
| `GET /chunks/{chunk_id}` | One chunk with its offsets, token count, and digests |
| `GET /chunkers` | Registered chunker versions; the default is marked |
| `GET /chunking/configurations` | Every chunking configuration that has been used |

Unknown normalizations, chunk sets, or chunks return 404; deleted documents 409;
unknown chunkers and invalid sizes or overlaps 422; a Silver artifact that fails
its digest check 500. These request errors are raised before a pipeline run exists.
Chunking quarantine records also appear in `GET /documents/{id}/quarantine`.

## Parameters

`chunk_size` is the maximum number of tokens per chunk (8 to 8192, default 256).
`overlap` is the maximum number of tokens a chunk shares with the previous one
(0 to half of `chunk_size`, default `chunk_size // 8`: 32 for 256, 64 for 512).
The default leaves headroom below the 512-token limit of common embedding
models, because `words@1` counts approximate but do not equal subword counts.

## Tokenizer `words@1`

Tokens are runs of word characters of at most 16 characters (so identifiers and
encoded blobs count as several tokens), single CJK or kana characters, and single
punctuation or symbol characters. Tokens never contain whitespace, and every
non-whitespace character belongs to one token. Chunks begin and end only at token
boundaries, so a chunk is always an exact slice of the Silver text without
surrounding whitespace. The tokenizer has no dependencies and needs no downloads.

## Chunkers

| Chunker | Units packed into chunks | Overlap |
| --- | --- | --- |
| `fixed@1` | Single tokens: windows of exactly `chunk_size` tokens (the last may be shorter) | Exactly `overlap` tokens |
| `sentence@1` | Sentences; a longer sentence is cut at line breaks, then spaces, then tokens | Trailing whole sentences that fit |
| `recursive@1` (default) | The largest paragraphs, sentences, lines, words, or tokens that fit | As `sentence@1` |

All three share one packing algorithm. Units are packed greedily up to
`chunk_size`. A new chunk may begin with an overlap carried from the end of the
previous one, never the whole previous chunk, so chunk starts and ends strictly
increase. For `sentence@1` and `recursive@1`, the overlap is made of whole
sentences (or paragraphs). Only if the previous chunk ended at a weaker boundary
(a line break, a space, or inside a word) may it instead be whole lines or whole
words. An overlap never begins at a weaker boundary than the previous chunk
ended at, so when no whole sentence fits the budget there is no overlap.
`overlap` is therefore a maximum for these chunkers.

`recursive@1` cuts only where needed: a paragraph that fits stays whole, so its
chunks tend to end at paragraph breaks. `sentence@1` always cuts into sentences
and fills chunks across paragraphs. Line breaks rank below sentences, so
hard-wrapped text (plain text files, PDF lines) is cut at sentence ends rather
than at visual line ends. Semantic chunking remains deferred after M4: the built-in
`hashing@1` model measures lexical overlap, not meaning (see [embeddings.md](embeddings.md)).

Sentence detection (shared by both structure-aware chunkers) ends a sentence
after `.`, `!`, `?`, or an ellipsis and any closing quotes or brackets, when
whitespace and a character other than a lowercase letter follow; after `。`,
`！`, or `？` even without whitespace; and at every blank line. A single `.`
does not end a sentence after a single letter (initials, "e.g."), a listed
abbreviation (`Dr.`, `Mr.`, `vs.`, `Fig.`, ...), or a number at the start of a
line (`3. Ingest`). A chunker's version must be bumped whenever its output
changes for any input, including changes to sentence detection or the tokenizer.

## Identity and idempotency

```text
fingerprint  = SHA-256(canonical JSON {schema_version, chunker, tokenizer, chunk_size, overlap, rules})
chunk_set_id = UUIDv5(normalization_id, "chunking:" + fingerprint)
chunk_id     = UUIDv5(chunk_set_id, "chunk:" + chunk_index)
quarantine   = UUIDv5(normalization_id, "quarantine:chunking:" + fingerprint)
```

Chunks derive from the Silver artifact, not the version, because one version can
have several Silver artifacts with different text (ADR-010). Each configuration
is stored once in `chunking_configurations` with its full canonical JSON, so the
fingerprint can be recomputed from the registry.

A repeated request finds the existing chunk set and returns `unchanged` without
reading Silver or writing rows. A different chunker, tokenizer, size, overlap, or
rule set creates a parallel chunk set; existing sets are never modified. The
chunk set records `chunks_sha256`, the SHA-256 of its chunks as canonical JSON;
rows read back from PostgreSQL reproduce it.

## Validation and quarantine

`DEFAULT_CHUNK_RULES` in `ragforge.processing.chunking.validation` holds the
last seven rules below. The `chunk` violation is recorded when the chunker itself
raises an error:

| Rule | Rejects |
| --- | --- |
| `chunk` | Chunker failures (`chunker_error`) |
| `input_identity` | Silver input whose version, normalization ID, or text digest does not derive |
| `non_empty` | No chunks, or a chunk with only whitespace |
| `offsets` | Offsets outside the text, or slices with surrounding whitespace |
| `ordering` | Chunk starts or ends that do not strictly increase |
| `coverage` | Non-whitespace text that is in no chunk |
| `token_bounds` | Token counts that differ from the tokenizer's or exceed `chunk_size` |
| `overlap_bounds` | Consecutive chunks sharing more than `overlap` tokens |

A correct chunker never violates these rules; they are the gate that proves a
chunk set is a faithful view of its input before anything is persisted. Rules
compose (`DEFAULT_CHUNK_RULES + RuleSet((MyRule(),))`) and are part of the
fingerprint. A quarantine decision is final for its configuration: repeating the
request returns the existing record without reading Silver, and remediation is an
explicit new configuration.

PostgreSQL also enforces the invariants it can express: positive token counts,
`end_offset > start_offset`, `length(text) = end_offset - start_offset`, a unique
`(chunk_set, chunk_index)`, one chunk set per `(normalization, fingerprint)`, and
composite foreign keys tying chunks to their set's version and sets to their
normalization's version.

## Storage, transactions, and failures

Chunk text lives in PostgreSQL (`chunks`) next to its offsets, token count, and
SHA-256, because embedding and lexical retrieval read chunks individually. The
configuration, chunk set, chunks, lineage edge (`normalized_document` to
`chunk_set`, transformation `chunking:<chunker>`), and attempt/run success commit
in one transaction under a per-chunk-set advisory lock. A failed commit leaves
nothing behind.

Before chunking, the Silver object is read in full and its size and SHA-256 are
compared with the normalization record, and its normalization ID and text digest
with the row. A missing or altered object raises `ArtifactIntegrityError` and is
not retried. Transient object-storage and connection errors are retried up to
`RAGFORGE_CHUNKING_MAX_ATTEMPTS` (default 3) with exponential backoff from
`RAGFORGE_RETRY_BACKOFF_SECONDS`; every attempt is its own `stage_attempts` row.
Normalization and chunking share this runner (`ragforge.processing.stage`).

Metrics: `ragforge_stage_runs_total{stage="chunking", status}`,
`ragforge_stage_duration_seconds`, `ragforge_stage_retries_total`,
`ragforge_quarantined_total{stage="chunking", rule}`, and
`ragforge_chunks_created_total{chunker}`.

## Benchmark

`ragforge benchmark-chunking` parses and normalizes files exactly as the pipeline
does, without storage, then runs every registered chunker with the same
parameters. Every column except throughput is deterministic for a fixed corpus.

| Column | Meaning |
| --- | --- |
| `chunks`, `mean`, `min`, `max` | Chunk count and tokens per chunk |
| `fill` | Mean tokens per chunk divided by `chunk_size` |
| `dup` | Extra tokens stored because of overlap, relative to the corpus |
| `end:para`, `end:sent` | Share of chunk ends inside a document at a paragraph break, or at a sentence end or stronger |
| `end:mid` | Share of chunk ends with no whitespace after them (inside a word or URL) |
| `start:sent` | Share of chunks after the first that begin a sentence |
| `tok/s` | Corpus tokens chunked per second (best of `--repeat` runs) |

### Results (2026-12-04)

```powershell
uv run ragforge benchmark-chunking RAGForge_Blueprint.md IMPLEMENTATION_PLAN.md tests/fixtures --repeat 5
uv run ragforge benchmark-chunking RAGForge_Blueprint.md IMPLEMENTATION_PLAN.md tests/fixtures --chunk-size 128 --repeat 5
```

The corpus is 15 documents and 6,627 `words@1` tokens. The two planning documents
hold 5,831 tokens (88%). The 13 fixtures that pass normalization have 7 to 171
tokens each, so almost all of them become a single chunk. The 7 fixtures that
normalization rejects (`binary.txt`, `empty.txt`, `boilerplate-only.html`,
`mojibake.md`, `corrupt.pdf`, `encrypted.pdf`, `scanned.pdf`) are skipped.

`chunk_size=256`, `overlap=32` (the defaults):

| Chunker | chunks | mean | min | max | fill | dup | end:para | end:sent | end:mid | start:sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed@1` | 40 | 185.7 | 7 | 256 | 0.73 | 0.12 | 0.0% | 0.0% | 56.0% | 8.0% |
| `recursive@1` | 43 | 169.7 | 7 | 255 | 0.66 | 0.10 | 92.9% | 92.9% | 0.0% | 96.4% |
| `sentence@1` | 41 | 175.7 | 7 | 256 | 0.69 | 0.09 | 65.4% | 92.3% | 0.0% | 96.2% |

`chunk_size=128`, `overlap=16`:

| Chunker | chunks | mean | min | max | fill | dup | end:para | end:sent | end:mid | start:sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed@1` | 67 | 111.3 | 7 | 128 | 0.87 | 0.13 | 5.8% | 9.6% | 38.5% | 7.7% |
| `recursive@1` | 72 | 98.9 | 7 | 128 | 0.77 | 0.07 | 84.2% | 87.7% | 0.0% | 89.5% |
| `sentence@1` | 67 | 106.0 | 7 | 128 | 0.83 | 0.07 | 59.6% | 86.5% | 0.0% | 88.5% |

- `sentence@1` and `recursive@1` never ended a chunk inside a word. `fixed@1` did
  so at 56.0% of its chunk ends within a document at size 256 and 38.5% at size 128.
- `recursive@1` ended the most chunks at paragraph breaks (92.9% and 84.2%, against
  65.4% and 59.6% for `sentence@1`). The cost is 7.5% more chunks than `fixed@1` at
  both sizes and the lowest fill.
- Overlap duplicated 7–10% of the corpus for the structure-aware chunkers and
  12–13% for `fixed@1`, because their overlap is whole sentences up to the budget
  rather than exactly `overlap` tokens.
- The small fixtures pull the mean and fill down: every document shorter than
  `chunk_size` is one partly filled chunk, which is why the minimum is 7 tokens.
- Every column except `tok/s` was identical across three invocations at each
  size. Best-of-5 throughput ranged from about 0.37 to 1.17 million tokens per
  second on an Intel Core i7-1165G7 laptop (Windows 11). Differences between runs
  were larger than differences between chunkers, so these results do not rank
  the chunkers by speed.

These figures measure boundary placement and size, not retrieval quality. A
retrieval comparison needs the M5 evaluation harness.

## Known limitations

- `words@1` approximates subword token counts; chunk lengths must be checked
  against the embedding model's tokenizer in M4.
- Sentence detection is rule-based and English-centric beyond CJK full stops:
  unlisted abbreviations can end a sentence early, and sentences that begin with
  a lowercase letter are joined to the previous one.
- Combining marks that Python does not class as word characters (for example in
  Indic scripts) count as separate tokens, which overcounts and only makes chunks
  smaller.
- A chunk set is built in memory; documents are bounded by the ingestion size limit.
- Orchestration (M6, [orchestration.md](orchestration.md)) runs only the default
  configuration; other configurations are chunked explicitly per Silver artifact.
