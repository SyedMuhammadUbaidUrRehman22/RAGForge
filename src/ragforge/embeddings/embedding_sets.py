"""Embedding configuration, identity, and digests as pure functions."""

import hashlib
from collections.abc import Sequence
from typing import Any
from uuid import UUID

import orjson

from ragforge.domain.identity import configuration_fingerprint, embedding_model_id
from ragforge.embeddings.models import EmbeddingModel
from ragforge.embeddings.validation import EmbeddingCandidate, EmbeddingInput
from ragforge.processing.validation import RuleSet

SCHEMA_VERSION = "1"


def model_fingerprint(model: EmbeddingModel) -> str:
    return configuration_fingerprint(model.configuration())


def model_identity(model: EmbeddingModel) -> UUID:
    """The `model_id` of a model's registry row, whether or not the row exists yet."""

    return embedding_model_id(model_fingerprint(model))


def embedding_configuration(
    model: EmbeddingModel,
    input_rules: RuleSet[EmbeddingInput],
    vector_rules: RuleSet[EmbeddingCandidate],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "model": model.model,
        "model_fingerprint": model_fingerprint(model),
        "input_rules": input_rules.configuration(),
        "vector_rules": vector_rules.configuration(),
    }


def vectors_digest(entries: Sequence[tuple[UUID, str]]) -> str:
    """SHA-256 of `[{chunk_id, vector_sha256}, ...]` in chunk order as canonical JSON."""

    payload = [{"chunk_id": str(chunk), "vector_sha256": sha} for chunk, sha in entries]
    return hashlib.sha256(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS)).hexdigest()
