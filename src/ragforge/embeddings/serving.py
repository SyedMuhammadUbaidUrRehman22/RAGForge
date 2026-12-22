"""Which embedding model serves when a request names none.

The configured default model (`RAGFORGE_DEFAULT_EMBEDDING_MODEL`) serves until a model
migration is promoted. From then on the latest row of `serving_models` decides, and the
setting is ignored. Services ask on every request, so a promotion or a rollback reaches
the API, event consumers, and Dagster at once, without a restart.

A process that does not have the serving model registered refuses the request. Falling back
to another model would search an index that is no longer kept complete, and would write new
documents to it, without anyone noticing.
"""

from uuid import UUID

from sqlalchemy import Connection, Engine, text

from ragforge.embeddings.embedding_sets import model_identity
from ragforge.embeddings.models import EmbedderRegistry, EmbeddingModel


def promoted_model(connection: Connection) -> tuple[UUID, str] | None:
    """The ID and name of the model promotions and rollbacks chose; None before the first."""

    row = connection.execute(
        text(
            "SELECT s.model_id, m.model FROM serving_models s "
            "JOIN embedding_models m ON m.model_id = s.model_id "
            "ORDER BY s.serving_id DESC LIMIT 1"
        )
    ).first()
    return None if row is None else (row[0], row[1])


def registered_model(registry: EmbedderRegistry, model_id: UUID, name: str) -> EmbeddingModel:
    """The registered model with exactly this identity; ValueError when there is none."""

    for model in registry.models():
        if model_identity(model) == model_id:
            return model
    raise ValueError(
        f"embedding model {name} ({model_id}) is not registered in this process; declare it in "
        "RAGFORGE_SENTENCE_TRANSFORMER_MODELS exactly as it was when it was first used"
    )


def serving_model(connection: Connection, registry: EmbedderRegistry) -> EmbeddingModel:
    promoted = promoted_model(connection)
    return registry.resolve() if promoted is None else registered_model(registry, *promoted)


def resolve_model(
    engine: Engine, registry: EmbedderRegistry, selector: str | None
) -> EmbeddingModel:
    """The selected model, or the serving model when `selector` is None."""

    if selector is not None:
        return registry.resolve(selector)
    with engine.connect() as connection:
        return serving_model(connection, registry)
