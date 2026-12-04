"""Each integration test owns a fresh schema and, when needed, a disposable bucket."""

import os
from collections.abc import Iterator
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from minio import Minio
from sqlalchemy import Engine, create_engine, text

from ragforge.config import Settings
from ragforge.ingestion.service import IngestionService
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService


@pytest.fixture
def database() -> Iterator[Engine]:
    url = os.getenv("RAGFORGE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set RAGFORGE_TEST_DATABASE_URL to run database integration tests")
    schema = "test_ingestion_" + uuid4().hex
    admin = create_engine(url)
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    try:
        with engine.begin() as connection:
            config = Config("alembic.ini")
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
            command.upgrade(config, "head")
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture
def ingestion(database: Engine) -> Iterator[IngestionService]:
    endpoint = os.getenv("RAGFORGE_TEST_MINIO_ENDPOINT")
    if not endpoint:
        pytest.skip("set RAGFORGE_TEST_MINIO_ENDPOINT to run object-storage integration tests")
    suffix = uuid4().hex
    settings = Settings(
        minio_endpoint=endpoint,
        bronze_bucket="test-bronze-" + suffix,
        silver_bucket="test-silver-" + suffix,
        retry_backoff_seconds=0,
    )
    client = Minio(
        settings.minio_endpoint,
        access_key=settings.minio_access_key,
        secret_key=settings.minio_secret_key.get_secret_value(),
        secure=settings.minio_secure,
    )
    service = IngestionService(database, client, settings)
    try:
        yield service
    finally:
        for bucket in (settings.bronze_bucket, settings.silver_bucket):
            if client.bucket_exists(bucket):
                for item in client.list_objects(bucket, recursive=True):
                    client.remove_object(bucket, item.object_name)
                client.remove_bucket(bucket)


@pytest.fixture
def normalization(ingestion: IngestionService) -> NormalizationService:
    return NormalizationService(ingestion.engine, ingestion.objects, ingestion.settings)


@pytest.fixture
def chunking(ingestion: IngestionService) -> ChunkingService:
    return ChunkingService(ingestion.engine, ingestion.objects, ingestion.settings)
