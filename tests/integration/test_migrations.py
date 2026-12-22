"""PostgreSQL migration and uniqueness contract check."""

from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError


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


@pytest.mark.integration
def test_chunking_migration_downgrades_and_reapplies(database: Engine) -> None:
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0003")
        assert "chunker_fingerprint" in {
            c["name"] for c in inspect(connection).get_columns("chunks")
        }
        assert not inspect(connection).has_table("chunk_sets")
        command.upgrade(config, "head")
        columns = {c["name"] for c in inspect(connection).get_columns("chunks")}
        assert inspect(connection).has_table("chunking_configurations")
    assert {"chunk_set_id", "text_sha256", "start_offset"} <= columns
    assert "chunker_fingerprint" not in columns


def _insert(connection: Connection, table: str, **values: object) -> None:
    names = ", ".join(values)
    placeholders = ", ".join(f":{name}" for name in values)
    connection.execute(text(f"INSERT INTO {table} ({names}) VALUES ({placeholders})"), values)


@pytest.mark.integration
def test_chunk_constraints_enforce_ownership_and_exact_slices(database: Engine) -> None:
    document, version, other_version, normalization, chunk_set, run = (uuid4() for _ in range(6))
    digest, fingerprint = "a" * 64, "b" * 64
    with database.begin() as connection:
        _insert(connection, "documents", document_id=document, source="t", source_uri="t://d")
        for v, sha in ((version, digest), (other_version, "c" * 64)):
            _insert(
                connection,
                "document_versions",
                version_id=v,
                document_id=document,
                content_sha256=sha,
                storage_uri="s3://b/k",
                mime_type="text/plain",
            )
        _insert(connection, "pipeline_runs", run_id=run, correlation_id=run, status="succeeded")
        _insert(
            connection,
            "normalized_documents",
            normalization_id=normalization,
            document_id=document,
            version_id=version,
            run_id=run,
            parser_version="text@1",
            schema_version="1",
            fingerprint=fingerprint,
            title="t",
            char_count=10,
            text_sha256=digest,
            storage_uri="s3://b/n",
            artifact_sha256=digest,
            artifact_bytes=10,
        )
        connection.execute(
            text(
                "INSERT INTO chunking_configurations (fingerprint, chunker_version, "
                "tokenizer_version, chunk_size, overlap, configuration) "
                "VALUES (:f, 'fixed@1', 'words@1', 8, 2, '{}')"
            ),
            {"f": fingerprint},
        )
    chunk_set_row = {
        "chunk_set_id": chunk_set,
        "normalization_id": normalization,
        "document_id": document,
        "fingerprint": fingerprint,
        "run_id": run,
        "chunk_count": 1,
        "token_count": 2,
        "chunks_sha256": digest,
    }
    # A chunk set must belong to the version of its normalization.
    with pytest.raises(IntegrityError), database.begin() as connection:
        _insert(connection, "chunk_sets", **chunk_set_row, version_id=other_version)
    with database.begin() as connection:
        _insert(connection, "chunk_sets", **chunk_set_row, version_id=version)

    chunk_row = {
        "chunk_set_id": chunk_set,
        "document_id": document,
        "chunk_index": 0,
        "text_sha256": digest,
        "token_count": 2,
        "start_offset": 3,
    }
    for bad in (
        {"version_id": other_version, "text": "ab cd", "end_offset": 8},  # wrong owner
        {"version_id": version, "text": "ab cd", "end_offset": 9},  # not the slice length
    ):
        with pytest.raises(IntegrityError), database.begin() as connection:
            _insert(connection, "chunks", chunk_id=uuid4(), **chunk_row, **bad)
    with database.begin() as connection:
        _insert(
            connection,
            "chunks",
            chunk_id=uuid4(),
            **chunk_row,
            version_id=version,
            text="ab cd",
            end_offset=8,
        )

    # Chunking quarantine is scoped to its Silver input.
    quarantine = {
        "run_id": run,
        "document_id": document,
        "version_id": version,
        "stage": "chunking",
        "fingerprint": fingerprint,
        "reason": "r",
    }
    with pytest.raises(IntegrityError), database.begin() as connection:
        _insert(connection, "quarantine_records", quarantine_id=uuid4(), **quarantine)
    with database.begin() as connection:
        _insert(
            connection,
            "quarantine_records",
            quarantine_id=uuid4(),
            **quarantine,
            normalization_id=normalization,
        )

    # The older schema cannot hold chunk sets, so the downgrade refuses to discard them.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0003")


@pytest.mark.integration
def test_embedding_migration_downgrades_and_reapplies(database: Engine) -> None:
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0004")
        assert inspect(connection).has_table("embedding_records")
        assert not inspect(connection).has_table("embedding_vectors")
        command.upgrade(config, "head")
        assert not inspect(connection).has_table("embedding_records")
        columns = {c["name"] for c in inspect(connection).get_columns("quarantine_records")}
    assert "chunk_set_id" in columns


@pytest.mark.integration
def test_embedding_constraints_enforce_vector_shape_and_scope(database: Engine) -> None:
    document, version, normalization, chunk_set, run, model = (uuid4() for _ in range(6))
    digest = "a" * 64
    with database.begin() as connection:
        _insert(connection, "documents", document_id=document, source="t", source_uri="t://d")
        _insert(
            connection,
            "document_versions",
            version_id=version,
            document_id=document,
            content_sha256=digest,
            storage_uri="s3://b/k",
            mime_type="text/plain",
        )
        _insert(connection, "pipeline_runs", run_id=run, correlation_id=run, status="succeeded")
        _insert(
            connection,
            "normalized_documents",
            normalization_id=normalization,
            document_id=document,
            version_id=version,
            run_id=run,
            parser_version="text@1",
            schema_version="1",
            fingerprint=digest,
            title="t",
            char_count=10,
            text_sha256=digest,
            storage_uri="s3://b/n",
            artifact_sha256=digest,
            artifact_bytes=10,
        )
        connection.execute(
            text(
                "INSERT INTO chunking_configurations (fingerprint, chunker_version, "
                "tokenizer_version, chunk_size, overlap, configuration) "
                "VALUES (:f, 'fixed@1', 'words@1', 8, 2, '{}')"
            ),
            {"f": digest},
        )
        _insert(
            connection,
            "chunk_sets",
            chunk_set_id=chunk_set,
            normalization_id=normalization,
            document_id=document,
            version_id=version,
            fingerprint=digest,
            run_id=run,
            chunk_count=1,
            token_count=2,
            chunks_sha256=digest,
        )
        connection.execute(
            text(
                "INSERT INTO embedding_models (model_id, model, provider, model_name, dimension, "
                "distance, normalized, fingerprint, configuration) VALUES (:id, 'hashing@1', "
                "'ragforge', 'feature-hashing', 2, 'cosine', true, :f, '{}')"
            ),
            {"id": model, "f": digest},
        )
    vector = {
        "model_id": model,
        "text_sha256": digest,
        "vector_sha256": digest,
        "norm": 1.0,
        "run_id": run,
    }
    for bad in (
        {"dimension": 2, "vector": b"\x00" * 4},  # bytes do not hold two float32 values
        {"dimension": 3, "vector": b"\x00" * 12},  # not the model's dimension
    ):
        with pytest.raises(IntegrityError), database.begin() as connection:
            _insert(connection, "embedding_vectors", **vector, **bad)
    with database.begin() as connection:
        _insert(connection, "embedding_vectors", **vector, dimension=2, vector=b"\x00" * 8)

    # Embedding quarantine is scoped to its chunk set.
    quarantine = {
        "run_id": run,
        "document_id": document,
        "version_id": version,
        "stage": "embedding",
        "fingerprint": digest,
        "reason": "r",
    }
    with pytest.raises(IntegrityError), database.begin() as connection:
        _insert(connection, "quarantine_records", quarantine_id=uuid4(), **quarantine)
    with database.begin() as connection:
        _insert(
            connection,
            "quarantine_records",
            quarantine_id=uuid4(),
            **quarantine,
            chunk_set_id=chunk_set,
        )

    # The older schema cannot hold vectors, so the downgrade refuses to discard them.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0004")


@pytest.mark.integration
def test_retrieval_migration_downgrades_reapplies_and_keeps_recorded_runs(
    database: Engine,
) -> None:
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0005")
        assert not inspect(connection).has_table("lexical_postings")
        assert "ix_chunks_text" not in {
            i["name"] for i in inspect(connection).get_indexes("chunks")
        }
        command.upgrade(config, "head")
        for table in ("lexical_texts", "retrieval_runs", "retrieval_hits", "evaluation_runs"):
            assert inspect(connection).has_table(table)

    fingerprint = "a" * 64
    with database.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO retrieval_configurations (fingerprint, method, configuration) "
                "VALUES (:f, 'bm25', '{}')"
            ),
            {"f": fingerprint},
        )
        connection.execute(
            text(
                "INSERT INTO retrieval_runs (retrieval_run_id, correlation_id, fingerprint, "
                "query_text, query_limit, filters, corpus_sha256, chunk_set_count, "
                "duration_seconds) VALUES (:id, :id, :f, 'q', 10, '{}', :f, 0, 0)"
            ),
            {"id": uuid4(), "f": fingerprint},
        )
    with pytest.raises(IntegrityError), database.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO retrieval_configurations (fingerprint, method, configuration) "
                "VALUES (:f, 'magic', '{}')"
            ),
            {"f": "b" * 64},
        )
    # Recorded runs are evidence for benchmark results; the downgrade refuses to drop them.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0005")


@pytest.mark.integration
def test_lakehouse_migration_downgrades_reapplies_and_keeps_recorded_commits(
    database: Engine,
) -> None:
    tables = {
        "iceberg_tables",
        "iceberg_namespace_properties",
        "lakehouse_commits",
        "lakehouse_commit_tables",
        "lakehouse_exports",
        "lakehouse_evaluation_pins",
    }
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0009")
        assert not tables & set(inspect(connection).get_table_names())
        command.upgrade(config, "head")
        assert tables <= set(inspect(connection).get_table_names())

    run = uuid4()
    with database.begin() as connection:
        _insert(connection, "pipeline_runs", run_id=run, correlation_id=run, status="succeeded")
        connection.execute(
            text(
                "INSERT INTO lakehouse_commits (run_id, operation, complete, source_time) "
                "VALUES (:run, 'sync', true, now())"
            ),
            {"run": run},
        )
    # Without its commits, nothing could tell which Iceberg snapshots count.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0009")


@pytest.mark.integration
def test_model_migration_schema_downgrades_reapplies_and_keeps_decisions(
    database: Engine,
) -> None:
    tables = {
        "model_migrations",
        "model_migration_reports",
        "model_migration_evaluations",
        "model_migration_transitions",
        "serving_models",
    }
    with database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0010")
        assert not tables & set(inspect(connection).get_table_names())
        command.upgrade(config, "head")
        assert tables <= set(inspect(connection).get_table_names())

    old, new, migration, second = (uuid4() for _ in range(4))
    with database.begin() as connection:
        for model, digit in ((old, "a"), (new, "b")):
            connection.execute(
                text(
                    "INSERT INTO embedding_models (model_id, fingerprint, model, provider, "
                    "model_name, dimension, distance, normalized, configuration) "
                    "VALUES (:id, :f, :name, 'test', 'test', 8, 'cosine', true, '{}')"
                ),
                {"id": model, "f": digit * 64, "name": f"model-{digit}@1"},
            )
        start = (
            "INSERT INTO model_migrations (migration_id, incumbent_model_id, candidate_model_id, "
            "status) VALUES (:id, :old, :new, 'building')"
        )
        connection.execute(text(start), {"id": migration, "old": old, "new": new})
    for parameters, constraint in (
        ({"id": second, "old": old, "new": new}, "uq_model_migrations_open"),
        ({"id": second, "old": old, "new": old}, "ck_model_migrations_models"),
    ):
        with pytest.raises(IntegrityError, match=constraint), database.begin() as connection:
            connection.execute(text(start), parameters)
    # A verdict cannot contradict its own list of failures.
    with (
        pytest.raises(IntegrityError, match="ck_model_migration_reports_verdict"),
        database.begin() as connection,
    ):
        connection.execute(
            text(
                "INSERT INTO model_migration_reports (report_id, migration_id, dataset, "
                "dataset_sha256, corpus_sha256, chunk_set_count, query_count, k, "
                "max_regression, passed, failures, comparisons) VALUES (:id, :id, 'd', :f, :f, "
                "1, 1, 1, 0, true, '[\"recall fell\"]', '[]')"
            ),
            {"id": migration, "f": "c" * 64},
        )
    # Without these rows every process would serve its configured default model again.
    with pytest.raises(DBAPIError, match="refuses to discard"), database.begin() as connection:
        config = Config("alembic.ini")
        config.attributes["connection"] = connection
        command.downgrade(config, "0010")
