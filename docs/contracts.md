# Data Contracts

The executable version-one contracts live in `ragforge.domain.contracts`.

| Contract | Purpose |
| --- | --- |
| `SourceDocument` | Source URI, original artifact reference, MIME type, timestamps, metadata |
| `Document`, `DocumentVersion` | Stable source identity and immutable content versions |
| `NormalizedDocument` | Silver artifact: canonical text, title, language, metadata, warnings, source spans, parser/schema versions, configuration fingerprint |
| `NormalizationRecord` | Control-plane row for a Silver artifact: producing run, digests, size, storage URI, creation time |
| `SourceSpan` | A located source region (such as a PDF page) as offsets into normalized text |
| `ChunkingConfiguration` | Registry entry for one chunking configuration: chunker, tokenizer, size, overlap, canonical JSON |
| `ChunkSetRecord` | All chunks of one Silver artifact under one configuration: counts, digest, producing run |
| `Chunk` | Gold record: an exact slice of Silver text with offsets, token count, and SHA-256 |
| `EmbeddingModelRecord` | Registry entry for one embedding model configuration: provider, weights revision, dimension, distance, input limit, canonical JSON |
| `EmbeddingSetRecord` | Vectors of one chunk set under one embedding configuration: counts, new vectors, digest, producing run |
| `ChunkEmbedding` | One chunk's float32 vector and its SHA-256 |
| `PipelineRun`, `StageAttempt` | Run identity, subject (stage, input, document), status, timing, outcome, and durable failure details |
| `PipelineFailure` | An input whose latest run of a stage failed, with run and attempt counts, first and last failure times, and the latest error |
| `QuarantineRecord`, `Violation` | Rejected input with stage, run, fingerprint, reason, and failed rules |
| `LineageEdge` | Explicit provenance between records |
| `RetrievalQuery`, `RetrievalHit`, `RetrievalRun` | Stable retrieval request/result lineage |
| `EvaluationExample` | Versioned relevance expectations |
| `ModelMigration`, `MigrationTransition` | Replacing the serving embedding model: both models, status, and every transition with its correlation ID and note |
| `MigrationReport`, `ConfigurationComparison` | The stored evidence of a promotion: one dataset and corpus digest, metrics of both models per configuration, verdict |

Identity rules:

```text
document_id      = UUIDv5(source namespace, source + canonical source URI)
version_id       = UUIDv5(document_id, lowercase SHA-256)
fingerprint      = SHA-256(canonical sorted-key JSON of a stage configuration)
normalization_id = UUIDv5(version_id, "normalization:" + fingerprint)
quarantine_id    = UUIDv5(stage input, "quarantine:" + stage + ":" + fingerprint)
chunk_set_id     = UUIDv5(normalization_id, "chunking:" + fingerprint)
chunk_id         = UUIDv5(chunk_set_id, "chunk:" + chunk index)
model_id         = UUIDv5(embedding-model namespace, "embedding-model:" + model fingerprint)
embedding_set_id = UUIDv5(chunk_set_id, "embedding:" + fingerprint)
vector key       = (model_id, chunk text SHA-256)
edge_id          = UUIDv5(lineage namespace, parent + child + transformation)
```

The stage input is the document version for normalization, the Silver
artifact (`normalization_id`) for chunking, and the chunk set for embedding.

PostgreSQL enforces source identity, content-version, normalization
`(version, fingerprint)`, quarantine `(version, normalization, chunk set, stage, fingerprint)`,
chunking-configuration `fingerprint`, chunk-set `(normalization, fingerprint)`,
chunk `(chunk set, index)`, embedding-model `fingerprint`, vector `(model, text digest)`,
embedding-set `(chunk set, fingerprint)`, stage-attempt, and lineage uniqueness.

## Version-one changes in M2

`NormalizedDocument` was defined in M0 but unused. M2 adds its identity,
provenance, digest, warning, and fingerprint fields, and replaces the untyped
`source_offsets` map with `source_spans`. Creation time moved to
`NormalizationRecord` so the artifact is deterministic (ADR-009).
`QuarantineRecord` gains `document_id`, `fingerprint`, and `violations`.

## Version-one changes in M3

`Chunk` was defined in M0 but unused. Its ID now derives from a chunk set, which
derives from the Silver artifact rather than the version, because one version can
have several Silver artifacts with different text (ADR-010). `Chunk` gains
`chunk_set_id`, `normalization_id`, `text_sha256`, and the configuration
`fingerprint` (replacing `chunker_fingerprint`). `ChunkingConfiguration` and
`ChunkSetRecord` are new. `QuarantineRecord` gains `normalization_id`, set for
chunking rejections.

## Version-one changes in M4

`EmbeddingRecord` was defined in M0 but unused; it is replaced by
`EmbeddingModelRecord`, `EmbeddingSetRecord`, and `ChunkEmbedding`. Vectors are
keyed by model and chunk text digest rather than by chunk, so unchanged text is
never embedded twice (ADR-011). `QuarantineRecord` gains `chunk_set_id`, set for
embedding rejections.

## Version-one changes in M5

`RetrievalQuery.text` is limited to 4096 characters. `RetrievalHit` adds
`document_id`, `version_id`, and `retriever_ranks` (rank in each first-stage
list, plus `first_stage` when reranked). `RetrievalRun` drops `run_id`, because a
query is not a pipeline run, and adds `correlation_id`, the configuration
`fingerprint`, `corpus_sha256`, `chunk_set_count`, and `duration_seconds`.
`EvaluationExample.example_id` is a dataset-scoped string, not a UUID, and
`relevant_evidence` lists passages that mark relevant chunks (ADR-012).

## Version-one changes in M6

`PipelineRun` adds its subject: `stage`, `document_id`, `input_type` (`source`,
`version`, `normalization`, `chunk_set`, `embedding_set`, or `corpus`), and
`input_id`, all optional because runs recorded before migration `0007` have no
subject. It also carries its `attempts`. `StageAttempt` exposes the existing
`outcome`, `duration_seconds`, and `byte_count` columns. `PipelineFailure` is new.

Orchestration models live with their modules rather than in the domain contracts,
because they describe operations rather than data: `StageReport`, `DocumentStatus`,
and `StageCheckpoint` in `ragforge.orchestration.pipeline`, and `Finding` and
`ReconciliationReport` in `ragforge.orchestration.reconciliation`. A
`reconciliation_reports` row stores each report's findings as JSON.

Run subjects for each stage:

| Stage | `input_type` | `input_id` |
| --- | --- | --- |
| ingestion | `source` | canonical source URI |
| normalization | `version` | `version_id` |
| chunking | `normalization` | `normalization_id` |
| lexical_indexing, embedding | `chunk_set` | `chunk_set_id` |
| indexing | `embedding_set` | `embedding_set_id` |
| reconciliation | `corpus` | the checks run, comma-separated |

## Version-one changes in M8

Events are contracts too. `EventEnvelope` and the version-one payloads
`DocumentIngestedV1`, `DocumentDeletedV1`, `StageCompletedV1`,
`DocumentQuarantinedV1`, and `EventDeadLetteredV1` are in `ragforge.domain.events`.
They version differently from the contracts above, because old messages stay in
topics and in `dead_letters`: `envelope_version` covers the envelope, and
`schema_version` covers the payload of one event type. Within a version, fields are only
added, and readers ignore unknown fields. Golden files in `tests/fixtures/events/`
freeze each published version. See [events.md](events.md).

`DeadLetter`, `DeadLetterFilter`, and `EventStatus` describe operations, so they live in
`ragforge.events.dead_letters`.

## Version-one changes in M9

`LakehouseCommit` names the Iceberg snapshot of every table that belongs together, as a
`LakehouseTableState` each, and `EvaluationPin` says which commit reproduces the corpus of a
recorded evaluation. The Iceberg tables are contracts too. They are defined in
`ragforge.lakehouse.tables`, with a description of every column, and version by table: a new
version only adds optional columns or widens a type, `record_version` tells which version
wrote a row, and a commit keeps the schema of its time. Reports of lakehouse operations live
with their modules in `ragforge.lakehouse`. Run subjects of the `lakehouse_*` stages have
`input_type` `corpus` and `input_id` `lakehouse`. See [lakehouse.md](lakehouse.md).

## Version-one changes in M10

Migration 0011 adds `model_migrations`, `model_migration_reports`,
`model_migration_evaluations`, `model_migration_transitions`, and `serving_models`, whose
latest row names the model that serves. A migration can be `promoted` only with a passing
report of its own, which a foreign key enforces. `Lineage` in
`ragforge.orchestration.lineage` is the response of the lineage endpoints. The five tables hold
decisions, so the downgrade refuses while a migration exists. No existing contract changed.
See [model-migration.md](model-migration.md) and [lineage.md](lineage.md).
