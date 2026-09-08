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
    settings = Settings(minio_endpoint=endpoint, bronze_bucket="test-ingestion-" + uuid4().hex)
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
        if client.bucket_exists(settings.bronze_bucket):
            for item in client.list_objects(settings.bronze_bucket, recursive=True):
                client.remove_object(settings.bronze_bucket, item.object_name)
            client.remove_bucket(settings.bronze_bucket)
