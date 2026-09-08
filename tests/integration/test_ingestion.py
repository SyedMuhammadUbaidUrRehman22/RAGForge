"""M1 acceptance: real PostgreSQL transactions and MinIO object storage."""

from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.identity import document_id
from ragforge.ingestion.service import IngestionService

pytestmark = pytest.mark.integration


def test_unchanged_changed_reverted_and_deleted(
    ingestion: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "example.md"
    path.write_bytes(b"original\n")
    first = ingestion.ingest_file(path)
    second = ingestion.ingest_file(path.parent / "." / path.name)
    assert first.document_id == second.document_id
    assert first.version_id == second.version_id
    assert second.outcome == "unchanged"
    with patch.object(ingestion.objects, "put_object", wraps=ingestion.objects.put_object) as put:
        assert ingestion.ingest_file(path).outcome == "unchanged"
        put.assert_not_called()
    path.write_bytes(b"changed\n")
    changed = ingestion.ingest_file(path)
    assert changed.version_id != first.version_id
    assert ingestion.get_document(first.document_id).current_version_id == changed.version_id
    assert len(ingestion.versions(first.document_id)) == 2
    assert ingestion.delete_document(first.document_id).lifecycle_state == "deleted"
    assert len(ingestion.versions(first.document_id)) == 2
    path.write_bytes(b"original\n")
    assert ingestion.ingest_file(path).outcome == "unchanged"
    assert ingestion.get_document(first.document_id).current_version_id == first.version_id
    assert ingestion.get_document(first.document_id).lifecycle_state == "active"
    objects = list(ingestion.objects.list_objects(ingestion.settings.bronze_bucket, recursive=True))
    assert len(objects) == 2
    for version in ingestion.versions(first.document_id):
        key = version.storage_uri.split("/", 3)[3]
        response = ingestion.objects.get_object(ingestion.settings.bronze_bucket, key)
        try:
            assert response.read() in {b"original\n", b"changed\n"}
        finally:
            response.close()
            response.release_conn()


def test_concurrent_duplicates(ingestion: IngestionService, tmp_path: Path) -> None:
    path = tmp_path / "concurrent.txt"
    path.write_bytes(b"same content" * 10000)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(ingestion.ingest_file, [path] * 4))
    assert [result.outcome for result in results].count("created") == 1
    assert len({result.version_id for result in results}) == 1
    assert len(ingestion.versions(results[0].document_id)) == 1
    assert (
        len(list(ingestion.objects.list_objects(ingestion.settings.bronze_bucket, recursive=True)))
        == 1
    )


def test_upload_failure_preserves_current_version(
    ingestion: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "failure.txt"
    path.write_bytes(b"original")
    first = ingestion.ingest_file(path)
    path.write_bytes(b"new")
    with (
        patch.object(ingestion.objects, "put_object", side_effect=OSError("test upload failure")),
        pytest.raises(OSError),
    ):
        ingestion.ingest_file(path)
    assert ingestion.get_document(first.document_id).current_version_id == first.version_id
    assert len(ingestion.versions(first.document_id)) == 1
    with ingestion.engine.connect() as connection:
        failed = connection.execute(
            text("SELECT byte_count, error_type FROM stage_attempts WHERE outcome='failed'")
        ).one()
        assert failed == (3, "OSError")
        assert (
            connection.scalar(text("SELECT count(*) FROM pipeline_runs WHERE status='failed'")) == 1
        )


def test_database_failure_leaves_no_completed_version_and_retry_reuses_object(
    ingestion: IngestionService,
    tmp_path: Path,
) -> None:
    path = tmp_path / "rollback.txt"
    path.write_bytes(b"retryable content")

    def fail_commit(connection: object) -> None:
        raise RuntimeError("injected transaction commit failure")

    original_upload = ingestion._upload

    def upload_then_break_commit(*args: object) -> None:
        original_upload(*args)
        event.listen(ingestion.engine, "commit", fail_commit, once=True)

    with (
        patch.object(ingestion, "_upload", side_effect=upload_then_break_commit),
        pytest.raises(RuntimeError, match="commit failure"),
    ):
        ingestion.ingest_file(path)
    with ingestion.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM document_versions")) == 0
        assert connection.scalar(text("SELECT count(*) FROM documents")) == 0
        assert (
            connection.scalar(text("SELECT count(*) FROM pipeline_runs WHERE status='failed'")) == 1
        )
    with patch.object(ingestion.objects, "put_object", wraps=ingestion.objects.put_object) as put:
        result = ingestion.ingest_file(path)
        assert result.outcome == "created"
        put.assert_not_called()


def test_api_upload_detail_history_health_and_delete(ingestion: IngestionService) -> None:
    correlation = str(uuid4())
    with TestClient(create_app(ingestion)) as client:
        response = client.post(
            "/documents",
            files={"file": ("api.pdf", b"%PDF-original")},
            headers={"X-Correlation-ID": correlation},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["correlation_id"] == correlation
        document = body["document_id"]
        assert (
            client.get(f"/documents/{document}").json()["current_version_id"] == body["version_id"]
        )
        assert len(client.get(f"/documents/{document}/versions").json()) == 1
        duplicate = client.post("/documents", files={"file": ("api.pdf", b"%PDF-original")})
        assert duplicate.json()["outcome"] == "unchanged"
        assert client.delete(f"/documents/{document}").json()["lifecycle_state"] == "deleted"
        assert client.get("/health").json() == {"status": "ok"}
        assert "ragforge_stage_runs_total" in client.get("/metrics").text
        assert client.get(f"/documents/{uuid4()}").status_code == 404
        assert client.post("/documents", files={"file": ("../secret.txt", b"x")}).status_code == 422
        assert client.post("/documents", files={"file": ("image.exe", b"x")}).status_code == 422
        with patch.object(
            ingestion, "check_health", side_effect=IntegrityError("", {}, Exception())
        ):
            assert client.get("/health").status_code == 503


def test_cli_and_supported_files(ingestion: IngestionService, tmp_path: Path) -> None:
    for extension in (".md", ".txt", ".html", ".pdf"):
        path = tmp_path / ("document" + extension)
        path.write_bytes(b"original bytes")
        with patch("ragforge.cli.IngestionService.from_settings", return_value=ingestion):
            result = CliRunner().invoke(app, ["ingest", str(path)])
        assert result.exit_code == 0, result.output
        assert '"outcome":"created"' in result.output


def test_size_limit(ingestion: IngestionService) -> None:
    ingestion.settings.max_document_bytes = 4
    with pytest.raises(ValueError, match="size limit"):
        ingestion.ingest(BytesIO(b"12345"), "upload", "upload://local/large.txt", "large.txt")
    with ingestion.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM document_versions")) == 0
    with pytest.raises(KeyError):
        ingestion.get_document(document_id("upload", "upload://local/large.txt"))


def test_snapshot_matches_hash_if_source_changes(
    ingestion: IngestionService, tmp_path: Path
) -> None:
    path = tmp_path / "changing.txt"
    path.write_bytes(b"snapshot bytes")
    original_upload = ingestion._upload

    def mutate_source_before_upload(*args: object) -> None:
        path.write_bytes(b"different bytes")
        original_upload(*args)

    with patch.object(ingestion, "_upload", side_effect=mutate_source_before_upload):
        result = ingestion.ingest_file(path)
    version = ingestion.versions(result.document_id)[0]
    response = ingestion.objects.get_object(
        ingestion.settings.bronze_bucket, version.storage_uri.split("/", 3)[3]
    )
    try:
        assert response.read() == b"snapshot bytes"
    finally:
        response.close()
        response.release_conn()


def test_current_version_must_belong_to_document(ingestion: IngestionService) -> None:
    first = ingestion.ingest(BytesIO(b"one"), "upload", "upload://local/one.txt", "one.txt")
    other = ingestion.ingest(BytesIO(b"two"), "upload", "upload://local/two.txt", "two.txt")
    with pytest.raises(IntegrityError), ingestion.engine.begin() as connection:
        connection.execute(
            text("UPDATE documents SET current_version_id=:version WHERE document_id=:document"),
            {"version": other.version_id, "document": first.document_id},
        )
