"""Qdrant collections: one per embedding model, rebuildable from PostgreSQL.

A point's ID is its chunk ID, so re-indexing overwrites rather than duplicates,
and a chunk has one point per model. Payloads hold identifiers and provenance
only; text and vectors remain authoritative in PostgreSQL.
"""

from uuid import UUID

from qdrant_client import QdrantClient, models

from ragforge.config import Settings
from ragforge.domain.errors import ArtifactIntegrityError
from ragforge.observability import observe_vector

DISTANCES = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}
KEYWORD_FIELDS = ("document_id", "version_id", "chunk_set_id", "source")


def make_client(settings: Settings) -> QdrantClient:
    # The compatibility check would contact the server while services start up.
    return QdrantClient(
        url=settings.qdrant_url,
        timeout=settings.qdrant_timeout_seconds,
        check_compatibility=False,
    )


def collection_name(prefix: str, model: str, model_id: UUID) -> str:
    """`<prefix>_<name>-<version>_<first 12 hex digits of model_id>`."""

    return f"{prefix}_{model.replace('@', '-')}_{model_id.hex[:12]}"


def ensure_collection(client: QdrantClient, name: str, dimension: int, distance: str) -> None:
    """Create the collection if needed; an existing one must have the same vector shape."""

    expected = DISTANCES[distance]
    if not _exists(client, name):
        try:
            with observe_vector("create_collection", name):
                client.create_collection(
                    name, vectors_config=models.VectorParams(size=dimension, distance=expected)
                )
        except Exception:
            # Another indexer may have created it first; the check below decides.
            if not _exists(client, name):
                raise
        for field in KEYWORD_FIELDS:
            with observe_vector("create_payload_index", name):
                client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
    with observe_vector("get_collection", name):
        params = client.get_collection(name).config.params.vectors
    if not isinstance(params, models.VectorParams) or (params.size, params.distance) != (
        dimension,
        expected,
    ):
        raise ArtifactIntegrityError(
            f"Qdrant collection {name} does not have {dimension} {distance} vectors"
        )


def _exists(client: QdrantClient, name: str) -> bool:
    with observe_vector("collection_exists", name):
        return client.collection_exists(name)


def count_chunk_set(client: QdrantClient, name: str, chunk_set: UUID) -> int:
    match = models.FieldCondition(key="chunk_set_id", match=models.MatchValue(value=str(chunk_set)))
    with observe_vector("count", name):
        return client.count(name, count_filter=models.Filter(must=[match]), exact=True).count
