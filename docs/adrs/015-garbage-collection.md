# ADR-015: Garbage-collect sets of inactive versions, then unreferenced vectors and postings

Status: Accepted

## Context

Vectors (`embedding_vectors`) and lexical texts with their postings are
content-addressed and shared (ADR-011, ADR-012). Nothing points at a row: an
embedding set uses the vectors of its model whose text digests appear among its
chunks, and a lexical index set uses its analyzer's texts the same way. The
pipeline never deletes a set. Every superseded version and deleted document
therefore kept its sets, vectors, and postings for good, and storage grew
without bound.

- Retrieval reads only the current versions of active documents. Reconciliation
  already treats every other chunk set as stale and purges its Qdrant points
  (ADR-013).
- A version can become current again, by re-ingesting its content. Re-embedding
  costs model calls, and Sentence Transformers output is not bit-reproducible, so
  sets should not disappear the moment a version is replaced.
- Embedding and lexical indexing read the cache outside their write transaction.
  A sweep running in between could delete a row that the new set then relies on.

## Decision

- A new reconciliation check, `garbage`, runs last, so the `vectors` check purges
  stale points first. It has two steps:
  1. An embedding set or lexical index set is collectable when its chunk set
     belongs to a deleted document or a superseded version, and the later of the
     document's `updated_at` and the set's `created_at` is older than
     `RAGFORGE_GARBAGE_RETENTION_SECONDS` (default 7 days). Ingestion bumps
     `updated_at` on every change, so the window is never shorter than intended.
     The set, and its lineage edges, are deleted.
  2. Vectors and lexical texts that no remaining set references are swept, one
     page of 1,000 primary keys per transaction. Postings are deleted with their
     text. Migration 0008 indexes `lexical_postings (analyzer, text_sha256)`, so
     the cascade does not scan every posting.
- Models and configurations are not criteria. Sets of current versions are kept
  under every model, so the old-model vectors that embedding migration (M10)
  needs stay.
- A report lists the collectable sets and the rows a sweep would delete. A repair
  deletes them. The nightly `reconciliation_schedule` repairs, which makes it the
  periodic collection.
- Concurrency:
  - A set is deleted under `FOR SHARE` on its document row, after rechecking that
    it is still collectable. Ingestion's update that makes a version current
    waits for the deletion to commit. The pipeline then finds no set and rebuilds
    it.
  - A sweep page holds a fixed advisory lock exclusively. Every transaction that
    creates an embedding set or a lexical index set holds it shared. Before
    committing, it stores again any vector or text it read that a sweep has since
    removed.

## Consequences

Storage tracks the current corpus plus the retention window, and the
`ragforge_stored_records` and `ragforge_storage_bytes` gauges now fall as well as
rise. Restoring a version within the window costs nothing. After the window, the
pipeline rebuilds its sets. Only texts that no other retained set shares are
embedded and analyzed again, so vectors from non-deterministic models can differ
from the originals. Each collected set is one finding in the reconciliation
report, like `stale_points`. Older normalizations or chunking configurations of
a current version are not collected: they are current by the same definition
reconciliation uses. The extra index costs some storage and insert time for
postings. In a measurement on 400k synthetic postings, it cut a sweep of 4,000
texts from 90 s to 0.4 s.
