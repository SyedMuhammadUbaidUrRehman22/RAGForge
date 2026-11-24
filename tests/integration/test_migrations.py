"""PostgreSQL migration and uniqueness contract check."""

from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import IntegrityError


@pytest.mark.integration
def test_normalization_migration_downgrades_and_reapplies(database: Engine) -> None:
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0002")
        assert "text" in {
            c["name"] for c in inspect(connection).get_columns("normalized_documents")
        }
        command.upgrade(config, "head")
        columns = {c["name"] for c in inspect(connection).get_columns("normalized_documents")}
    assert {"normalization_id", "fingerprint", "artifact_sha256"} <= columns
    assert "text" not in columns


@pytest.mark.integration
def test_migrations_apply_twice_and_enforce_version_uniqueness(database: Engine) -> None:
    engine = database
    document = uuid4()
    first_version = uuid4()
    duplicate_version = uuid4()
    digest = "a" * 64

    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO documents (document_id, source, source_uri) "
                    "VALUES (:document_id, 'test', :source_uri)"
                ),
                {"document_id": document, "source_uri": f"test://{document}"},
            )
            connection.execute(
                text(
                    "INSERT INTO document_versions "
                    "(version_id, document_id, content_sha256, storage_uri, mime_type) "
                    "VALUES (:version_id, :document_id, :digest, 'test://object', 'text/plain')"
                ),
                {"version_id": first_version, "document_id": document, "digest": digest},
            )

        with pytest.raises(IntegrityError), engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO document_versions "
                    "(version_id, document_id, content_sha256, storage_uri, mime_type) "
                    "VALUES (:version_id, :document_id, :digest, 'test://duplicate', 'text/plain')"
                ),
                {"version_id": duplicate_version, "document_id": document, "digest": digest},
            )
    finally:
        with engine.begin() as connection:
            connection.execute(
                text("DELETE FROM documents WHERE document_id = :document_id"),
                {"document_id": document},
            )
        engine.dispose()
