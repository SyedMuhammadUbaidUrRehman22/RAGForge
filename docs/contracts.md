# M0 Data Contracts

The executable version-one contracts live in `ragforge.domain.contracts`.

| Contract | Purpose |
| --- | --- |
| `SourceDocument` | Source URI, original artifact reference, MIME type, timestamps, metadata |
| `Document`, `DocumentVersion` | Stable source identity and immutable content versions |
| `NormalizedDocument` | Versioned parser output and schema metadata |
| `Chunk` | Deterministic indexed text with offsets and chunker fingerprint |
| `EmbeddingRecord` | Model-specific vector state and input fingerprint |
| `PipelineRun`, `StageAttempt` | Run identity, status, timing, and durable failure details |
| `QuarantineRecord`, `LineageEdge` | Invalid-record retention and explicit provenance |
| `RetrievalQuery`, `RetrievalHit`, `RetrievalRun` | Stable retrieval request/result lineage |
| `EvaluationExample` | Versioned relevance expectations |

Identity rules:

```text
document_id = UUIDv5(source namespace, source + canonical source URI)
version_id  = UUIDv5(document_id, lowercase SHA-256)
chunk_id    = UUIDv5(version_id, chunker fingerprint + chunk index)
```

The initial PostgreSQL migration enforces source identity, content-version,
chunk-configuration, stage-attempt, embedding-input, and lineage uniqueness.
