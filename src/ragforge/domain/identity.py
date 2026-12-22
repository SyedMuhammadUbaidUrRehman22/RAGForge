"""Deterministic identifiers for immutable pipeline records."""

import hashlib
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID, uuid5

import orjson

SOURCE_NAMESPACE = UUID("8894ca87-70db-4b93-9a65-c9bc677c23e1")
LINEAGE_NAMESPACE = UUID("25144e7c-2625-4fc0-a094-278cbf8d05b9")
EMBEDDING_MODEL_NAMESPACE = UUID("5a0f3f8e-6d0b-4f43-9a51-4f1c2c7e8b6d")
DEAD_LETTER_NAMESPACE = UUID("c1f3b0de-0c56-4b0b-8a7e-3f3d9c2b7a41")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256(value: str, name: str) -> None:
    if not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters")


def document_id(source: str, canonical_source_uri: str) -> UUID:
    """Derive a stable document ID from its source and canonical URI."""

    return uuid5(SOURCE_NAMESPACE, f"{source}:{canonical_source_uri}")


def version_id(document: UUID, content_sha256: str) -> UUID:
    """Derive an immutable version ID from a document and content digest."""

    _require_sha256(content_sha256, "content_sha256")
    return uuid5(document, content_sha256)


def chunk_set_id(normalization: UUID, fingerprint: str) -> UUID:
    """Identify the chunks of one Silver artifact under one chunking configuration.

    Chunks derive from the normalization, not the version: one version can have
    several Silver artifacts (one per parser configuration) with different text.
    """

    _require_sha256(fingerprint, "fingerprint")
    return uuid5(normalization, f"chunking:{fingerprint}")


def chunk_id(chunk_set: UUID, chunk_index: int) -> UUID:
    """Derive a deterministic chunk ID from its chunk set and position."""

    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative")
    return uuid5(chunk_set, f"chunk:{chunk_index}")


def configuration_fingerprint(configuration: Mapping[str, Any]) -> str:
    """SHA-256 of canonical (sorted-key) JSON for a stage configuration."""

    return hashlib.sha256(orjson.dumps(configuration, option=orjson.OPT_SORT_KEYS)).hexdigest()


def normalization_id(version: UUID, fingerprint: str) -> UUID:
    """Identify the Silver output of one version under one configuration."""

    _require_sha256(fingerprint, "fingerprint")
    return uuid5(version, f"normalization:{fingerprint}")


def embedding_model_id(model_fingerprint: str) -> UUID:
    """Identify one immutable embedding model configuration in the registry."""

    _require_sha256(model_fingerprint, "model_fingerprint")
    return uuid5(EMBEDDING_MODEL_NAMESPACE, f"embedding-model:{model_fingerprint}")


def embedding_set_id(chunk_set: UUID, fingerprint: str) -> UUID:
    """Identify the vectors of one chunk set under one embedding configuration."""

    _require_sha256(fingerprint, "fingerprint")
    return uuid5(chunk_set, f"embedding:{fingerprint}")


def quarantine_id(stage_input: UUID, stage: str, fingerprint: str) -> UUID:
    """Identify the rejection of one stage input by one stage configuration.

    The input is the document version for normalization, the normalization
    (Silver artifact) for chunking, and the chunk set for embedding.
    """

    _require_sha256(fingerprint, "fingerprint")
    return uuid5(stage_input, f"quarantine:{stage}:{fingerprint}")


def lineage_edge_id(
    parent_type: str, parent_id: str, child_type: str, child_id: str, transformation: str
) -> UUID:
    """Identify one provenance edge so that re-recording it is idempotent."""

    return uuid5(
        LINEAGE_NAMESPACE, f"{parent_type}:{parent_id}>{child_type}:{child_id}@{transformation}"
    )
