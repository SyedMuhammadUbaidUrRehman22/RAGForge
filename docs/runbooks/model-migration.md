# Model migration and rollback

No alert points here directly. Come here when search quality or speed got worse after a promotion,
when a promotion is refused, or when `RagforgePipelineBacklogNotDraining` fires for `embedding`
after one ([stalled-work.md](stalled-work.md)).

## Roll back now

```powershell
uv run ragforge models rollback --note "<what you saw>"
```

It takes effect for the next query of every process. It needs PostgreSQL only, so it works while
Qdrant is down. It then embeds what was ingested since the promotion; read the result:

| Field | Meaning |
| --- | --- |
| `serving_model` | the model that answers from now on |
| `catch_up.failures`, `catch_up.coverage.pending` | documents still missing from vector search; BM25 finds them |
| `missing_points` | points the index lost; `null` when Qdrant did not answer |

Finish what is left once the cause is fixed:

```powershell
uv run ragforge backfill --all --stage embedding --stage indexing
uv run ragforge reconcile --check vectors --repair
uv run ragforge models list        # the serving model: pending must be 0
```

## Triage

1. **Which model serves, and since when?**

   ```powershell
   uv run ragforge models list
   uv run ragforge models migrations --limit 5
   docker compose exec postgres psql -U ragforge -d ragforge -c "SELECT s.created_at, m.model, s.reason FROM serving_models s JOIN embedding_models m USING (model_id) ORDER BY serving_id DESC LIMIT 5"
   ```

2. **Is it the model or the index?** `coverage.pending` above 0 means documents are missing, which
   looks like bad quality. Backfill first.

3. **Is it really worse?** Measure both on the questions people complain about. Add them to the
   dataset first:

   ```powershell
   uv run ragforge evaluate-retrieval <dataset> --model subword-hashing
   uv run ragforge evaluate-retrieval <dataset> --model hashing
   ```

## Refusals and errors

| Message | Cause and remedy |
| --- | --- |
| `the latest report did not pass` | The candidate lost too much. Cancel, or evaluate again with a better dataset. Do not raise `--max-regression` to get past it without writing down why |
| `the index of … lacks N chunk sets` | Run `ragforge models build` for the candidate, or a backfill for the incumbent |
| `documents changed during the evaluation` | Evaluate again, at a quieter time or on a stopped feed |
| `does not cover the corpus: … quarantined` | The candidate rejects some texts. See [quarantine-spike.md](quarantine-spike.md); promote with `--accept-quarantined` to accept the loss |
| `lacks N points its records promise` | Qdrant lost points: `ragforge reconcile --check vectors --repair` |
| `no longer serves, so its comparison …` | Somebody rolled back meanwhile. Cancel and start again |
| `another model migration is open` | `ragforge models migrations`, then promote or cancel it |
| `… is not registered in this process` | This process lacks the serving model's configuration. Give it the same `RAGFORGE_SENTENCE_TRANSFORMER_MODELS` as the others and restart it. If you cannot, roll back |
| `a later promotion is in effect` | Roll back the latest promotion first |

A build that stopped early had five failures in a row. `ragforge failures --stage embedding` names
the cause. Fix it and run the build again; it continues.

## Do not

- Edit `serving_models` or `model_migrations` by hand. The constraints refuse most shortcuts.
- Change `RAGFORGE_DEFAULT_EMBEDDING_MODEL` to switch models. It has no effect after the first
  promotion.
- Delete the old model's collection right after a promotion. It is the way back.
