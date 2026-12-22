# Embedding model migration (M10)

Replace the model that serves by another one: build its index beside the current one, measure
both on the same questions, promote the new one if it holds up, and go back if it does not.
[ADR-018](adrs/018-evidence-based-model-promotion.md) explains the decisions.

```text
start --> building --evaluate--> evaluated --promote--> promoted --rollback--> rolled_back
              |                      |
              `------- cancel -------+--> cancelled
```

## Walkthrough

```powershell
uv run ragforge models list                              # which model serves, and what each index covers
uv run ragforge models migrate subword-hashing --note "better recall on short questions"
uv run ragforge models build                             # embeds the corpus with the candidate
uv run ragforge models evaluate examples/retrieval/ragforge-docs.jsonl
uv run ragforge models promote --note "report passed"
uv run ragforge models rollback --note "slower than expected"
```

Commands after `migrate` act on the open migration. `rollback` acts on the promotion in
effect. `--migration <id>` names another one. `models migrations` lists migrations, and
`models show <id>` prints one with its reports, transitions, and the coverage of both indexes.

| Exit code | Meaning |
| --- | --- |
| 0 | Done |
| 1 | `build`: some documents failed. `evaluate`: the report did not pass |
| 2 | Refused: wrong state, unknown model, incomplete index. Nothing was changed |

| Endpoint | Behavior |
| --- | --- |
| `GET /models/embeddings` | Every model: whether it serves, its collection, its coverage of the corpus |
| `POST /models/embeddings/migrate` | JSON `{"candidate", "note"}`; opens a migration |
| `GET /models/embeddings/migrations`, `GET …/migrations/{id}` | History; one migration with reports, transitions, and coverage |
| `POST …/migrations/{id}/build` | Optional `{"document_ids", "limit"}`; builds up to `limit` documents (default 100) within the request |
| `POST …/migrations/{id}/evaluate` | Optional `{"k", "max_regression"}`; uses the dataset of `RAGFORGE_EVALUATION_DATASET` |
| `POST …/migrations/{id}/promote` | Optional `{"note", "accept_quarantined"}` |
| `POST …/migrations/{id}/rollback`, `…/cancel` | JSON `{"note"}`, which is required |

A refused transition is 409, an unknown model 422, an unknown migration 404. Repeat the build
request until `coverage.pending` is 0. For a large corpus, use the CLI or Dagster's
`model_migration_build_job` instead.

## Which model serves

A request or stage that names no model uses the serving model. The latest row of
`serving_models` says which one that is. Before the first promotion,
`RAGFORGE_DEFAULT_EMBEDDING_MODEL` decides; afterwards that setting is ignored. Every process
reads the row each time, so nothing has to be restarted.

A process that does not have the serving model registered refuses vector search and embedding
with an error that names the model. BM25 and requests with an explicit model still work. So
give every process the candidate's configuration before you promote it.

## Build

The corpus is the one retrieval serves: for each active document, the chunk set of its current
version. `build` embeds and indexes those that the candidate's index lacks, with the services
the pipeline uses.

- What is missing is read from PostgreSQL. A build that was stopped continues where it was,
  and a repeated one does nothing.
- Vectors are stored per model and text (ADR-011). A second migration to the same model
  generates only vectors for text it has not seen.
- One failing document does not stop the others. After five failures in a row the build stops,
  because the cause is probably shared.
- `--document` and `--limit` build a sample, for example to measure how long all of it takes.
- Texts longer than the candidate's input limit are quarantined for that model, like in the
  pipeline.

The incumbent's vectors, points, and records are never written. A test compares every one of
its points and stored vectors before and after a migration, and so does the
[showcase](showcase.md).

## Evaluate

Both models answer the dataset's questions over the same corpus with three configurations:
`vector`, `hybrid`, and `hybrid+proximity`. `bm25` uses no model, so it cannot tell them apart.
The dataset has the format of [retrieval evaluations](retrieval.md#evaluation).

The report passes when no configuration loses more than `--max-regression` (default 0.02) of
recall@K or nDCG@K. MRR is shown and not gated. It also counts the questions that became better
and worse, because an average can hide a trade.

The evaluation refuses to start while either index is incomplete, and is discarded when
documents changed while it ran: in both cases the two models would not have searched the same
corpus. Reports are never changed. The latest one counts, so a better dataset can overrule an
earlier verdict, visibly.

### Measured here

On this repository's documentation (41 files, 256 chunks) with the 32 questions of
`examples/retrieval/ragforge-docs.jsonl`, K = 10, corpus digest `845775171e9a…`:

| Configuration | Metric | `hashing@1` | `subword-hashing@1` | Change |
| --- | --- | ---: | ---: | ---: |
| vector | Recall | 0.250 | 0.688 | +0.438 |
| | MRR | 0.196 | 0.484 | +0.288 |
| | nDCG | 0.188 | 0.503 | +0.315 |
| hybrid | Recall | 0.594 | 0.844 | +0.250 |
| | MRR | 0.320 | 0.598 | +0.278 |
| | nDCG | 0.364 | 0.638 | +0.273 |
| hybrid + `proximity@1` | Recall | 0.641 | 0.672 | +0.031 |
| | MRR | 0.443 | 0.444 | +0.001 |
| | nDCG | 0.472 | 0.479 | +0.006 |

BM25 alone reaches recall 0.812 and nDCG 0.596 there. So `hashing@1` drags the hybrid far below BM25,
and `subword-hashing@1` lifts it slightly above. With the candidate, 17 questions improved in the
hybrid and 6 became worse. 32 questions are few, and the parameters of the new model were chosen while
looking at an earlier version of these documents, so expect less on other data. The
[showcase](showcase.md#a-measured-run) measures both on a corpus that played no part in that choice.

`subword-hashing@1` is a second deterministic model. It gives common words little weight and adds
character trigrams, so *retry* and *retried* share features. It was built to have a real
candidate where no weights can be downloaded. With a Sentence Transformers model the procedure
is the same: declare it in `RAGFORGE_SENTENCE_TRANSFORMER_MODELS`, restart the processes, and
migrate to it.

## Promote

1. The latest report must have passed.
2. Documents that arrived since the build are indexed.
3. The candidate's points are counted in Qdrant. Missing ones refuse the promotion.
4. In one transaction, under a lock: the migration is still `evaluated`, the incumbent of the
   comparison still serves, the index covers the corpus, and the switch is recorded.
5. Documents that arrived during the switch are indexed.

`corpus_changed_since_evaluation` in the result says that documents changed after the
measurement. That is normal in a live system, and worth a new evaluation when it was a lot.

Documents the candidate quarantined refuse the promotion, because vector search would lose them.
`--accept-quarantined` accepts that. BM25 still finds them.

## Roll back

`rollback` records the incumbent as serving again and then embeds with it what was ingested since
the promotion. The switch needs only PostgreSQL, so it also works while Qdrant is down; the result
then says what is missing. Until the catch-up is done, new documents are missing from vector
search but not from BM25. Only the latest promotion can be rolled back, so several are undone in
reverse order.

The runbook is [runbooks/model-migration.md](runbooks/model-migration.md).

## Guarantees and what enforces them

| Guarantee | Enforced by |
| --- | --- |
| One open migration | partial unique index `uq_model_migrations_open` |
| No promotion without a passing report of that migration | foreign key `fk_model_migrations_passed_report` over a generated column |
| A verdict matches its failures | check `ck_model_migration_reports_verdict` |
| Only the transitions above | check `ck_model_migration_transitions_allowed` |
| Both sides of a report measured the same data | the corpus digest is read from one snapshot before and after |
| Migration history is not lost | the downgrade of migration 0011 refuses while a migration exists |

## Metrics

`ragforge_serving_model_info{model}`, `ragforge_model_migrations{status}`, and
`ragforge_model_migration_documents{state}` are read from PostgreSQL
([observability.md](observability.md)). The embedding and indexing backlog follows the serving
model, so documents a new model lacks raise `RagforgePipelineBacklogNotDraining`.

## Limitations

- Old vectors, embedding sets, and collections of current documents are kept. No command retires
  a model.
- A build is one process and one document at a time.
- The dataset decides what "as good" means. 32 or 64 questions detect large changes only: one
  question more or less moves recall by 0.03 or 0.016.
- An answer in flight during a switch uses the model it started with.
- A document that was being embedded with the old model during a promotion can be missed by the
  catch-up. It then shows in the backlog, and a backfill completes it.
- Real embedding weights were not tested, because this environment cannot download them.
