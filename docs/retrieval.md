# Retrieval and retrieval evaluation (M5)

M5 serves queries over Gold chunks with BM25, vector search, or a hybrid of both,
optionally reranked, and measures the configurations against a labelled question
set. Every query and every evaluation is recorded with enough configuration to
reproduce it (ADR-012).

## Commands and endpoints

```powershell
uv run ragforge build README.md RAGForge_Blueprint.md docs   # every stage, default configurations
uv run ragforge lexical-index <chunk-set-uuid>
uv run ragforge retrieve "is Qdrant the source of truth" --method hybrid --reranker proximity
uv run ragforge retrieve "backoff" --method bm25 --document-id <uuid> --json --no-record
uv run ragforge rerankers
uv run ragforge evaluate-retrieval examples/retrieval/ragforge-docs.jsonl --k 10
uv run ragforge evaluate-retrieval set.jsonl --configuration bm25 --configuration hybrid+proximity
```

`ragforge build` runs ingest, normalize, chunk, lexical index, embed, and index for
each file (directories are expanded as in `benchmark-chunking`), one file at a
time. It prints the outcome of every stage. Since M6 it runs the checkpointed
`DocumentPipeline`, so a rerun on an unchanged corpus records no stage runs after
ingestion; Dagster runs the same pipeline per document partition
([orchestration.md](orchestration.md)).

| Endpoint | Purpose |
| --- | --- |
| `POST /chunk-sets/{id}/lexical-index` | Build the chunk set's lexical index (idempotent) |
| `POST /retrieve` | Run a `RetrievalRequest`; returns ranked chunks with text and provenance |
| `GET /retrieval-runs/{id}` | A recorded query: configuration fingerprint, corpus digest, hits |
| `GET /rerankers` | Registered rerankers |
| `GET /evaluation-runs` | Recorded benchmark runs with their metrics |

A `RetrievalRequest` has these fields:

- `query`: 1 to 4096 characters
- `limit`: 1 to 100, default 10
- `method`: `bm25`, `vector`, or `hybrid` (the default)
- `reranker` (optional)
- `model`: defaults to the serving model ([model-migration.md](model-migration.md))
- `chunking_fingerprint`: defaults to the default chunking configuration
- `filters`: only `document_ids`, a non-empty list of UUIDs

Unknown filters, rerankers, or models are rejected (HTTP 422, CLI exit 2).
`bm25` takes no model.

## Corpus

A query searches one chunk set per active document: the chunk set of the
document's current version under the selected chunking configuration. If several
Silver artifacts of that version were chunked with it, the most recent wins.
Deleted documents and old versions are excluded, even though their Qdrant points
remain until reconciliation purges them, because vector search filters on the
corpus's chunk set IDs.

BM25 searches the chunk sets that have a lexical index. Vector search covers the
chunk sets with an embedding set for the model, through the model's Qdrant
collection. The result reports both counts, so a partly built corpus is visible,
not silent. The corpus digest is the SHA-256 of the sorted chunk set IDs on each
side, so two runs with the same digest searched the same data.

## Lexical index and BM25

The analyzer `terms@1` splits text into `words@1` tokens (the same tokenizer that
counts chunk tokens), keeps tokens with at least one letter or digit, and
case-folds them (`Straße` → `strasse`). It does no stemming or stop-word removal.

Postings are content-addressed, like vectors (ADR-011):

- `lexical_texts`: one row per analyzer and chunk text SHA-256, with its length
- `lexical_postings`: one row per term of that text
- `lexical_index_sets`: records that a chunk set is indexed

Unchanged text is analyzed once across versions, documents, and chunking
configurations. Indexing verifies the chunk set digest first, and a rerun reads
nothing. The stage is `lexical_indexing`; it takes the same run records,
advisory lock, and retry policy as the other stages.

BM25 uses Lucene's formula, with `k1 = 1.2` and `b = 0.75`:

```
score(d, q) = Σ_t∈q  idf(t) · tf(t,d) · (k1 + 1) / (tf(t,d) + k1 · (1 − b + b · |d| / avgdl))
idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```

Statistics (`N`, `df`, `avgdl`) are computed over the query's corpus, so a
filtered query is scored against its own corpus. Repeated query terms count
once. Scores are summed with `math.fsum`, and ties are broken by chunk ID.

## Vector, hybrid, and reranking

Vector search embeds the query with the model's query prefix. It searches the
model's collection with a filter on the corpus's chunk set IDs.

Hybrid retrieval takes the top 100 (`retrieval_candidate_depth`) from each side.
It fuses them with reciprocal rank fusion, `Σ 1 / (60 + rank)`
(`retrieval_rrf_k`), and breaks ties by chunk ID. Each hit's `retriever_ranks`
gives its rank in each list.

A reranker rescores the top `max(limit, rerank_depth = 50)` first-stage
candidates, and the sort is stable. The first-stage rank is kept as
`retriever_ranks.first_stage`. The rerankers are:

- `proximity@1` (built in): `coverage · (1 + 0.5 · matched / window)`, where
  `coverage` is the fraction of distinct query terms present in the chunk and
  `window` is the shortest token span containing all of them. It is deterministic
  and needs no download.
- Cross-encoders: declared in `RAGFORGE_CROSS_ENCODER_MODELS` with a pinned
  revision (`ml` extra) and loaded lazily. They are unit-tested with a fake model
  only.

## Recording

A query records the following:

- `retrieval_configurations`: its configuration (method, analyzer, BM25
  parameters, chunking fingerprint, embedding model ID, depth, `rrf_k`, reranker
  and reranker configuration, keyed by fingerprint; the query text and limit
  are not part of it)
- `retrieval_runs`: the query, limit, filters, corpus digest, and duration
- `retrieval_hits`: each hit's rank, chunk, document, version, score, and
  per-retriever ranks

`--no-record` (CLI) skips this, and so do evaluation queries. Metrics:
`ragforge_retrieval_requests_total{method, reranked}` and
`ragforge_retrieval_duration_seconds{method}`.

## Evaluation

A dataset is JSON Lines. Paths are relative to `--root` (default: the current
directory) and resolve to document IDs exactly as `ragforge ingest` derives them:

```json
{"id": "q01", "question": "Which store is the source of truth?", "documents": ["docs/adrs/001-authoritative-storage.md"], "evidence": ["PostgreSQL"]}
```

A chunk is relevant when it is in the corpus, belongs to a listed document, and
(if `evidence` is given) contains one of the passages. Matching is case-folded
and whitespace-collapsed. Because relevance is computed from the corpus, the same
labels score any chunking configuration. Questions with no relevant chunk are
reported as unanswerable and excluded.

Metrics at K are averaged over answerable questions:

- chunk level: Recall@K, Precision@K, MRR, and nDCG@K
- document level: Recall@K and MRR over distinct documents in rank order

A recorded run (`evaluation_runs`) stores the dataset name and SHA-256, the
configuration fingerprint, the corpus digest, K, the aggregate metrics, and
per-question results.

## Benchmark

`examples/retrieval/ragforge-docs.jsonl` has 32 questions over this repository's
documentation. The corpus is 17 files built with `ragforge build README.md
RAGForge_Blueprint.md docs`, using default chunking and `hashing@1`. The results
below are at K = 10 (corpus digest `9c72aa6791fa…`). They are deterministic: a
rerun gave identical metrics.

| Configuration | R@10 | P@10 | MRR | nDCG@10 | doc R@10 | doc MRR | ms/query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.875 | 0.106 | 0.577 | 0.647 | 0.969 | 0.748 | 17.3 |
| vector (`hashing@1`) | 0.547 | 0.066 | 0.305 | 0.337 | 0.938 | 0.536 | 13.4 |
| hybrid | 0.812 | 0.097 | 0.515 | 0.568 | 0.969 | 0.731 | 21.2 |
| hybrid + `proximity@1` | 0.844 | 0.103 | 0.597 | 0.636 | 0.969 | 0.757 | 35.5 |

What the results show:

- `hashing@1` hashes word features, so it is a weaker lexical model, not a
  semantic one. Fusing it with BM25 lowers chunk-level quality, because it adds
  no signal BM25 lacks.
- The proximity reranker recovers most of the loss and gives the best MRR and
  document MRR.
- With a real embedding model the hybrid comparison would be meaningful. That
  run is not possible here, because model weights cannot be downloaded in this
  environment.
- Precision@10 is low by construction: most questions have one or two relevant
  chunks.
- Latencies are from one laptop-class container. They include PostgreSQL round
  trips and are not a capacity measurement.

## Limitations

- BM25 is computed in Python from postings fetched for the query terms. This is
  fine for thousands of chunks; large corpora need a dedicated engine
  (OpenSearch is in the blueprint) or SQL-side scoring.
- The vector filter lists every chunk set ID in the corpus, which grows with the
  number of documents. Filtering by a per-version "current" payload flag would
  scale better; reconciliation (M6) now purges stale points, which would keep
  such a flag honest.
- There is no stemming, no stop words, and no language-specific analyzer;
  `terms@2` would be a new analyzer version with parallel postings.
- Cross-encoder rerankers and real embedding models are unverified against real
  weights.
- Postings and lexical texts are garbage-collected like vectors: lexical index
  sets of deleted documents and superseded versions go after the retention
  period, and then any text no remaining set uses goes too, with its postings
  (ADR-015).
