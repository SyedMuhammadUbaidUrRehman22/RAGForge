# The showcase (M10)

One command demonstrates what this platform is for, on real services and with real failures:

```powershell
docker compose --profile streaming up -d --wait
uv run ragforge demo run
```

It needs the `streaming` extra. Without a broker it skips the outage and says so. It works in a
PostgreSQL schema, buckets, Qdrant collections, and topics of its own on the configured servers, and
removes them at the end, so it is safe next to your own data.

## The story

1. **Ingest** a generated corpus through every stage, from several concurrent clients.
2. **Change** 2% of the documents (at least four) and ingest all of them again. Unchanged ones are
   skipped after comparing their digest. Changed ones run every stage, and only their changed text is
   embedded.
3. **Migrate** from `hashing@1` to `subword-hashing@1`: build a second index, show that a promotion
   without a report is refused, evaluate, promote, trace ten hits back to the files they came from,
   roll back, and promote again without embedding anything.
4. **Break it.** Relay and workers run as separate processes on Redpanda. The embedding worker is
   killed in the middle of a document. Its replacement finds a model server that refuses connections,
   so retries run out and the events become dead letters. A healthy worker starts, the dead letters
   are replayed, and every document is searchable again.
5. **Reconcile.** Points and a Silver artifact are deleted behind the platform's back. One pass repairs
   them and the killed worker's unfinished run. The next pass finds nothing.

Each step checks its claim. The command exits 1 when one does not hold, and CI runs it as the
end-to-end test (`tests/e2e`).

## What it writes

`data/demo/<time>/`, or the directory given with `--output`:

| File | Contents |
| --- | --- |
| `showcase.md` | claims with evidence, before and after counts, throughput, retrieval quality, recovery, one full lineage, the timeline |
| `showcase.json` | the same as data, with the whole evaluation report |
| `logs/` | the logs of every worker, including the killed one |
| `corpus/` | the documents, the labelled questions, and `manifest.json` |

| Option | Default | Meaning |
| --- | --- | --- |
| `--documents` | 200 | size of the corpus |
| `--seed` | 7 | another corpus of the same kind |
| `--concurrency` | 4 | clients that ingest and query at the same time |
| `--queries` | 200 | queries per model in the load test |
| `--no-streaming` | | skip the outage |
| `--keep` | | keep the sandbox; `ragforge demo remove <name>` deletes it later |

An interrupted run can leave its sandbox behind. `demo remove` accepts only names of sandboxes.

## A measured run

`ragforge demo run --documents 500 --queries 500` on 2026-12-22, on a Windows laptop with 8 logical
CPUs and all services in Docker Desktop. All 18 checks passed in 746 seconds.

| | First ingest | After 10 of 500 changed |
| --- | ---: | ---: |
| Documents changed / unchanged | 500 / 0 | 10 / 490 |
| Stages run / skipped | 3000 / 0 | 550 / 2450 |
| Vectors generated / reused | 1000 / 0 | 10 / 10 |
| Seconds | 129.0 | 26.9 |

The second pass still reads and hashes every file, so one stage per document, the ingestion, always
runs.

| Load (4 clients) | Requests | Failed | Per second | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ingest, every stage | 500 | 0 | 3.9 | 1004 ms | 1190 ms |
| Hybrid queries, `hashing@1` | 500 | 0 | 6.0 | 630 ms | 863 ms |
| Hybrid queries, `subword-hashing@1` | 500 | 0 | 6.6 | 584 ms | 754 ms |

Queries are slow here. BM25 is computed in Python over the postings of every query term
([retrieval.md](retrieval.md#limitations)), and these documents share most of their words. With 50
documents the same load reached 24 queries per second.

Retrieval quality on 64 questions, K = 10:

| Configuration | Recall, old → new | MRR | nDCG |
| --- | ---: | ---: | ---: |
| vector | 0.844 → 0.992 | 0.567 → 0.926 | 0.624 → 0.932 |
| hybrid | 0.945 → 1.000 | 0.811 → 0.969 | 0.839 → 0.974 |
| hybrid + `proximity@1` | 0.844 → 0.867 | 0.638 → 0.640 | 0.685 → 0.693 |

The evaluation also shows that the proximity reranker hurts on this corpus. It scores how close the
query's words are to each other, which probably favours the paragraphs many documents share.

The outage: 10 documents changed, the embedding worker was killed while it held one of them, 20 retries
failed, 10 events became dead letters, and all 10 were replayed. 73 seconds after the change every
document was searchable again, and each had been embedded successfully exactly once. Most of that time
is worker start-up and the broker noticing that a consumer is gone. Reconciliation then repaired 33
findings: the killed run, the deleted points and artifact, and 30 sets of points of superseded
versions. The next pass found nothing.

## The corpus on its own

```powershell
uv run ragforge demo corpus .\data\corpus --documents 10000 --seed 7
uv run ragforge demo revise .\data\corpus --share 0.02
```

The same seed and size give the same bytes on every platform. `manifest.json` lists every file with its
SHA-256, so a corpus is identified by its manifest and does not have to be committed. Each document
describes a fictional service: facts only it states, and paragraphs that many documents share. The
labelled questions in `questions.jsonl` ask for those facts and work with
`ragforge evaluate-retrieval` and `ragforge models evaluate` (`--root` is the corpus directory). A
revision changes only a change log, so the questions stay valid.

## The load generator on its own

```powershell
uv run ragforge demo load --url http://localhost:8000 --upload .\data\corpus --concurrency 8
uv run ragforge demo load --questions .\data\corpus\questions.jsonl --requests 1000 --concurrency 8
```

It prints throughput, latency percentiles, and errors by kind, and exits 1 when a request failed. The
target treats this like any other traffic: queries are recorded, and uploads are ingested. The later
stages run when events or Dagster are on, or with `ragforge backfill --all`. It is a closed loop: each client waits for its answer before it sends the next request. So it measures what N
clients experience, not how the system behaves when requests keep arriving faster than it answers.

## Limitations

- The blueprint tells this story with 100,000 documents. The scenario is the same at any size, but it
  was run with the sizes named above, on one laptop. Nothing here is a capacity claim.
- Generated text is more regular than real text. The quality numbers compare the two models on this
  corpus only; [model-migration.md](model-migration.md) has a comparison on real documents.
- The two models are deterministic hashing models. The outage is a model that raises connection errors,
  not a network that really fails.
