"""Immutable, fingerprint-verified object storage conventions shared by all stages."""

import hashlib
from typing import BinaryIO

from minio import Minio
from minio.error import S3Error

from ragforge.config import Settings
from ragforge.domain.errors import ArtifactIntegrityError

MISSING_OBJECT_CODES = frozenset({"NoSuchKey", "NoSuchBucket"})
READ_BLOCK_BYTES = 1024 * 1024


def make_client(settings: Settings) -> Minio:
    return Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key.get_secret_value(),
        secure=settings.minio_secure,
    )


def object_uri(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def split_uri(uri: str) -> tuple[str, str]:
    scheme, _, rest = uri.partition("://")
    bucket, _, key = rest.partition("/")
    if scheme != "s3" or not bucket or not key:
        raise ValueError("storage URI must look like s3://bucket/key")
    return bucket, key


def ensure_bucket(client: Minio, bucket: str) -> None:
    if not client.bucket_exists(bucket):
        try:
            client.make_bucket(bucket)
        except S3Error as error:
            if error.code != "BucketAlreadyOwnedByYou":
                raise


def put_immutable(
    client: Minio,
    bucket: str,
    key: str,
    stream: BinaryIO,
    size: int,
    sha256: str,
    content_type: str,
) -> bool:
    """Write an object once. Returns False when a matching object already exists.

    A matching existing object is an orphan left by an earlier failed metadata
    commit and is safely reused. A mismatching one is never overwritten.
    """

    ensure_bucket(client, bucket)
    try:
        existing = client.stat_object(bucket, key)
    except S3Error as error:
        if error.code != "NoSuchKey":
            raise
    else:
        if existing.size != size or (existing.metadata or {}).get("x-amz-meta-sha256") != sha256:
            raise ArtifactIntegrityError(
                f"existing object {object_uri(bucket, key)} does not match its content fingerprint"
            )
        return False
    client.put_object(
        bucket, key, stream, size, content_type=content_type, metadata={"sha256": sha256}
    )
    return True


def read_verified(client: Minio, uri: str, sha256: str, size: int | None) -> bytes:
    """Read a whole object and prove it still matches its recorded size and digest.

    The recorded size bounds the read; when it is unknown only the digest is checked.
    """

    bucket, key = split_uri(uri)
    try:
        response = client.get_object(bucket, key)
    except S3Error as error:
        if error.code in MISSING_OBJECT_CODES:
            raise ArtifactIntegrityError(f"stored artifact {uri} is missing") from error
        raise
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in response.stream(READ_BLOCK_BYTES):
            total += len(chunk)
            if size is not None and total > size:
                break
            chunks.append(chunk)
    finally:
        response.close()
        response.release_conn()
    data = b"".join(chunks)
    if (size is not None and total != size) or hashlib.sha256(data).hexdigest() != sha256:
        raise ArtifactIntegrityError(f"stored artifact {uri} does not match its recorded SHA-256")
    return data
