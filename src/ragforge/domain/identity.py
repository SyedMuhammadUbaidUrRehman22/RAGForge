"""Deterministic identifiers for immutable pipeline records."""

import re
from uuid import UUID, uuid5

SOURCE_NAMESPACE = UUID("8894ca87-70db-4b93-9a65-c9bc677c23e1")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def document_id(source: str, canonical_source_uri: str) -> UUID:
    """Derive a stable document ID from its source and canonical URI."""

    return uuid5(SOURCE_NAMESPACE, f"{source}:{canonical_source_uri}")


def version_id(document: UUID, content_sha256: str) -> UUID:
    """Derive an immutable version ID from a document and content digest."""

    if not SHA256_PATTERN.fullmatch(content_sha256):
        raise ValueError("content_sha256 must be 64 lowercase hexadecimal characters")
    return uuid5(document, content_sha256)


def chunk_id(version: UUID, chunker_fingerprint: str, chunk_index: int) -> UUID:
    """Derive a deterministic chunk ID from its input version and configuration."""

    if chunk_index < 0:
        raise ValueError("chunk_index must be non-negative")
    return uuid5(version, f"{chunker_fingerprint}:{chunk_index}")
