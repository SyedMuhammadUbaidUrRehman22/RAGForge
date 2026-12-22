"""Each integration test owns a fresh schema and, when needed, a disposable bucket."""

import os
from collections.abc import Iterator
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from minio import Minio
from qdrant_client import QdrantClient
from sqlalchemy import Engine, create_engine, text

from ragforge.config import Settings
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalService
from ragforge.storage.runs import RunSubject, start_run

if TYPE_CHECKING:
    from ragforge.lakehouse.store import Lakehouse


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


@pytest.fixture
def embedding(ingestion: IngestionService) -> EmbeddingService:
    return EmbeddingService(ingestion.engine, ingestion.settings)


@pytest.fixture
def indexing(ingestion: IngestionService) -> Iterator[IndexingService]:
    url = os.getenv("RAGFORGE_TEST_QDRANT_URL")
    if not url:
        pytest.skip("set RAGFORGE_TEST_QDRANT_URL to run vector-index integration tests")
    settings = ingestion.settings.model_copy(
        update={"qdrant_url": url, "qdrant_collection_prefix": "test_" + uuid4().hex[:20]}
    )
    client = QdrantClient(url=url, check_compatibility=False)
    service = IndexingService(ingestion.engine, client, settings)
    try:
        yield service
    finally:
        for collection in client.get_collections().collections:
            if collection.name.startswith(settings.qdrant_collection_prefix + "_"):
                client.delete_collection(collection.name)
        client.close()


@pytest.fixture
def lexical(ingestion: IngestionService) -> LexicalIndexService:
    return LexicalIndexService(ingestion.engine, ingestion.settings)


@pytest.fixture
def retrieval(indexing: IndexingService) -> RetrievalService:
    return RetrievalService(indexing.engine, indexing.client, indexing.settings)


@pytest.fixture
def lakehouse(ingestion: IngestionService) -> Iterator["Lakehouse"]:
    """A lakehouse on the test's own schema and bucket, with no tables yet."""

    pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")
    from ragforge.lakehouse.store import Lakehouse

    settings = ingestion.settings.model_copy(
        update={
            "lakehouse_bucket": "test-lakehouse-" + uuid4().hex,
            "lakehouse_lock_timeout_seconds": 2,
        }
    )
    try:
        yield Lakehouse(ingestion.engine, ingestion.objects, settings)
    finally:
        bucket, client = settings.lakehouse_bucket, ingestion.objects
        if client.bucket_exists(bucket):
            for item in client.list_objects(bucket, recursive=True):
                client.remove_object(bucket, item.object_name)
            client.remove_bucket(bucket)


def record_run(engine: Engine, stage: str = "lakehouse_sync") -> UUID:
    """A running pipeline run, which every lakehouse commit must belong to."""

    run = uuid4()
    with engine.begin() as connection:
        start_run(connection, run, uuid4(), stage, RunSubject("corpus", "lakehouse"))
    return run
