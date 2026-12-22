# Lineage (M10)

Trace any retrieval hit back to the original bytes, and prove it.

```powershell
uv run ragforge retrieve "exponential backoff" --json          # prints retrieval_run_id
uv run ragforge lineage <retrieval-run-id> --rank 1
uv run ragforge lineage <retrieval-run-id> --rank 1 --verify
uv run ragforge lineage <chunk-id> --chunk
```

| Endpoint | Behavior |
| --- | --- |
| `GET /retrieval-runs/{id}/hits/{rank}/lineage?verify=false` | The path of one recorded hit |
| `GET /chunks/{id}/lineage?verify=false` | The path of a chunk, with every model that embedded it |

Unknown runs, ranks, and chunks are 404. With `--verify`, the command exits 1 when a step
contradicts its record.

## What a trace contains

```text
hit --> index --> embedding --> chunk --> Silver artifact --> Bronze bytes --> source
```

| Step | Identity | Version of what produced it |
| --- | --- | --- |
| `retrieval` | run, rank, score, rank per retriever | configuration and its fingerprint, corpus digest |
| `embeddings` | embedding set, collection, vector SHA-256 | model, weights revision, fingerprint |
| `chunk` | chunk, offsets, text, SHA-256 | chunker, tokenizer, size, overlap, fingerprint |
| `silver` | artifact, SHA-256, object URI | parser, schema, fingerprint |
| `bronze` | document version, SHA-256, object URI, size | none: these are the original bytes |
| `source` | document, source URI, whether it is still current | none |

`embeddings`, `chunk`, and `silver` also name the pipeline run that made them, so
`GET /pipeline/runs/{id}` shows its attempts, and its correlation ID opens the trace in Jaeger.
`edges` lists the recorded lineage edges between the steps. Hits found by BM25 name no model.

A hit stays traceable after its document changed or was deleted, because versions, artifacts, and
chunks are never deleted. Its embedding set may have been garbage-collected (ADR-015); the trace
then still names the model.

## What `verify` proves

A trace reads the records in PostgreSQL. `verify` compares them with the stored data:

| Check | Proof |
| --- | --- |
| `bronze` | the stored original has the recorded SHA-256 and size |
| `silver` | the artifact has the recorded SHA-256 and names these original bytes |
| `parsing` | the recorded parser, run again on the original, produces this very artifact |
| `chunking` | the chunk is exactly the slice of the artifact's text its offsets name |
| `edges` | every step is connected by a recorded edge |
| `embedding:<model>` | the vector has the recorded SHA-256, and the indexed point was made from this text |

Each check is `true`, `false` when the data contradicts the record, or `null` when it can no longer
be made, for example after garbage collection or when a parser version is not installed any more.
`source_spans` names the source regions a chunk covers, such as the pages of a PDF.

Verification reads two objects and parses one document, so it takes longer than a plain trace.

## Limitations

- The point's vector in Qdrant is not compared with PostgreSQL's, only the text it was made from.
- `parsing` can be proven only while the parser version is registered.
- Generated answers are outside this platform. An application that stores the
  `retrieval_run_id` and rank it used can be traced from its answer.
