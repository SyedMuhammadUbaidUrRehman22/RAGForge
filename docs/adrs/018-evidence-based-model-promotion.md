# ADR-018: Promote embedding models on stored evidence, through an append-only log

Status: Accepted

## Context

Every embedding model already has its own vectors and its own Qdrant collection (ADR-011),
so a second index can be built beside the first. What was missing is the decision. Which
model answers a query was a setting, `RAGFORGE_DEFAULT_EMBEDDING_MODEL`, read by each
process when it starts. Changing it has three problems:

- Nothing shows that the new model is better, or that its index is complete.
- The API, the workers, and Dagster restart one after the other. Until all have, some embed
  new documents with one model while others search with the other.
- Going back is another change of settings, and documents ingested in between are missing
  from the old index.

## Decision

- **PostgreSQL says which model serves.** `serving_models` is an append-only log, and its
  latest row decides. Every process reads it for each request or stage that names no model,
  so a promotion takes effect everywhere at once, without a restart. Until the first
  promotion the setting decides, as before.
- **A migration is a record with explicit states**: `building`, `evaluated`, `promoted`,
  `rolled_back`, `cancelled`. Every transition is kept with its time, correlation ID, and
  note. One migration is open at a time.
- **A promotion needs a report that passed.** A report compares both models on the same
  dataset, the same corpus digest, the same K, and the same retrieval configurations, and it
  links the recorded evaluations it was made from. It fails when any configuration loses more
  recall@K or nDCG@K than allowed. A foreign key on a generated column makes the rule hold in
  the database: a migration cannot be `promoted` without a passing report of its own,
  whatever code writes the row.
- **The incumbent's index is only read.** Build, evaluation, and promotion write to the
  candidate's collection. The incumbent's stays as it is, which is what makes a rollback
  immediate.
- **A promotion requires a complete index, a rollback requires nothing.** Before it switches,
  a promotion indexes what the candidate lacks and counts the points in Qdrant. A rollback is
  used when something is wrong, so it switches first, in PostgreSQL alone, and completes the
  incumbent's index afterwards.
- **An unknown serving model is an error.** A process that does not have the serving model
  registered refuses to embed or to search with vectors. Falling back to its own default would
  answer from the wrong index without anyone noticing.

## Consequences

- A query costs one more small read of PostgreSQL when it names no model.
- Deploy the new model's configuration to every process *before* the promotion. One that lacks
  it fails visibly afterwards.
- New documents are embedded with the serving model only. The other index falls behind until a
  rollback, or the next migration, catches up. Its vectors stay in PostgreSQL.
- Vectors and points of models that no longer serve are kept. Nothing retires a model yet.
- The gate is only as good as the dataset. It catches a regression on the questions it has.
- A changed setting before the first promotion still switches the model without an evaluation.
  The first promotion ends that.

## Alternatives

- **A Qdrant alias** that is switched between collections. It is atomic for searches, but a
  process also has to embed the query and new documents with the matching model, so the
  decision must be readable by all of them. Qdrant is also a rebuildable index (ADR-001), not
  a place for decisions.
- **Dual writes** to both models during a migration. This doubles the cost of every document,
  and the catch-up before and after the switch gives the same result.
- **Traffic splitting** between models. It needs relevance signals from users, which this
  platform does not have.
