# ADR-012: Content-addressed lexical index in PostgreSQL and recorded retrieval runs

Status: Accepted

## Context

M5 adds BM25, vector, hybrid, and reranked retrieval, and a benchmark comparing
them. The blueprint asks for retrieval results that can be traced to the
versions, models, and parameters that produced them, and for evaluation that can
be repeated.

- BM25 needs postings. A separate search engine (OpenSearch) is another system to
  run, back up, and reconcile. At the current scale, thousands of chunks,
  PostgreSQL holds postings comfortably.
- Chunk IDs change with every upstream change (ADR-010). Postings keyed by chunk
  would be rebuilt for unchanged text, which is the same problem ADR-011 solved
  for vectors.
- Qdrant still holds points of deleted documents and old versions until
  reconciliation purges them (M6, ADR-013), so it cannot define the corpus.
- A ranking can only be compared or reproduced if its configuration and corpus
  are known exactly.

## Decision

- Analyzers are versioned (`terms@1`). Postings are stored once per analyzer and
  chunk text SHA-256, in `lexical_texts` and `lexical_postings`.
  `lexical_index_sets` records which chunk sets are indexed. Indexing verifies the
  chunk set digest and analyzes only unknown texts.
- BM25 is scored in Python over the query's corpus, using Lucene's IDF with
  `k1 = 1.2` and `b = 0.75`.
- PostgreSQL defines the corpus: one chunk set per active document's current
  version under one chunking configuration. Vector search filters Qdrant on
  those chunk set IDs.
- Each retrieval configuration is registered by fingerprint. The fingerprint
  covers the method, analyzer, BM25 parameters, chunking fingerprint, embedding
  model ID, candidate depth, `rrf_k`, and the reranker with its configuration. A
  query records the fingerprint, a SHA-256 of the corpus's chunk set IDs, its
  filters, and every ranked hit with per-retriever ranks. Evaluation runs record
  the dataset SHA-256, fingerprint, corpus digest, K, and per-question metrics.
- Hybrid ranking uses reciprocal rank fusion (k = 60). Ties are broken by chunk
  ID everywhere, so rankings are deterministic.
- Migration `0006` refuses to downgrade while recorded runs exist.

## Consequences

Two runs with the same fingerprint and corpus digest searched the same data with
the same parameters, so benchmark rows are comparable and auditable. Unchanged
text is analyzed once. There is no extra service to run. The costs:

- BM25 latency grows with the postings fetched for common terms.
- The Qdrant filter grows with the number of documents.
- Postings that only inactive versions use stay until garbage collection deletes
  them after a retention period (ADR-015).

When the corpus outgrows PostgreSQL, the analyzer and fingerprint contract stay
as they are: an OpenSearch-backed lexical retriever becomes another registered
method, and its results are recorded the same way.
