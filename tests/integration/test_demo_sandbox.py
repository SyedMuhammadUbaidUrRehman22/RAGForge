"""The showcase's sandbox is a complete deployment that touches nothing beside it."""

import os
from io import BytesIO

import pytest
from sqlalchemy import create_engine, text

from ragforge.demo.sandbox import Sandbox
from ragforge.embeddings import HashingEmbedder, model_identity
from ragforge.embeddings.indexing import IndexingService
from ragforge.ingestion.service import IngestionService, upload_uri
from ragforge.orchestration.pipeline import DocumentPipeline, Services

pytestmark = pytest.mark.integration


def fill(services: Services) -> str:
    """Put one document through every stage and return its model collection's name."""

    data = b"# Note\n\nEvery store holds something now.\n"
    uploaded = services.ingestion.ingest(BytesIO(data), "upload", upload_uri("n.md"), "n.md")
    reports = DocumentPipeline(services).run(uploaded.document_id)
    assert [report.status for report in reports[1:]] == ["created"] * 5
    return services.indexing.collection("hashing@1", model_identity(HashingEmbedder()))


def test_a_sandbox_leaves_its_neighbours_alone(
    ingestion: IngestionService, indexing: IndexingService
) -> None:
    base = indexing.settings.model_copy(
        update={"database_url": os.environ["RAGFORGE_TEST_DATABASE_URL"]}
    )
    neighbour, sandbox = Sandbox(base), Sandbox(base)
    admin = create_engine(base.database_url)

    def left(name: str) -> tuple[bool, bool, bool]:
        """Whether a sandbox's schema, buckets, and collections exist."""

        settings = sandbox.settings if name == sandbox.name else neighbour.settings
        with admin.connect() as connection:
            schema = connection.scalar(
                text("SELECT count(*) FROM pg_namespace WHERE nspname = :name"), {"name": name}
            )
        collections = [c.name for c in indexing.client.get_collections().collections]
        return (
            bool(schema),
            ingestion.objects.bucket_exists(settings.bronze_bucket),
            any(collection.startswith(name) for collection in collections),
        )

    try:
        for box in (neighbour, sandbox):
            box.create()
            services = Services.from_settings(box.settings)
            try:
                collection = fill(services)
                assert indexing.client.count(collection, exact=True).count == 1
            finally:
                services.close()
            assert left(box.name) == (True, True, True)
        assert sandbox.remove() == []
        assert left(sandbox.name) == (False, False, False)
        assert left(neighbour.name) == (True, True, True)
        assert sandbox.remove() == []  # an interrupted removal can be repeated
    finally:
        for box in (neighbour, sandbox):
            assert box.remove() == []
        admin.dispose()
    assert left(neighbour.name) == (False, False, False)


def test_a_failed_removal_is_reported(indexing: IndexingService) -> None:
    unreachable = indexing.settings.model_copy(
        update={
            "database_url": "postgresql+psycopg://nobody:nopass@127.0.0.1:1/none",
            "database_connect_timeout_seconds": 1,
        }
    )
    assert Sandbox(unreachable).remove() == ["schema: OperationalError"]
