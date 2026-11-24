"""M2 acceptance: Silver records, quarantine, reprocessing, retries, and integrity."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from sqlalchemy import Row, event, text
from typer.testing import CliRunner
from urllib3.exceptions import ProtocolError

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.ingestion.service import IngestionResult, IngestionService, upload_uri
from ragforge.processing.service import NormalizationService
from ragforge.storage.objects import split_uri

pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).parents[1] / "fixtures" / "parsing"


def upload(ingestion: IngestionService, name: str, data: bytes) -> IngestionResult:
    return ingestion.ingest(BytesIO(data), "upload", upload_uri(name), name)


def attempts(service: NormalizationService, run: UUID) -> list[Row[Any]]:
    with service.engine.connect() as connection:
        return list(
            connection.execute(
                text(
                    "SELECT a.attempt_number, a.status, a.outcome, a.error_type, a.byte_count, "
                    "r.status AS run_status FROM stage_attempts a JOIN pipeline_runs r "
                    "USING (run_id) WHERE run_id=:run ORDER BY a.attempt_number"
                ),
                {"run": run},
            )
        )


def read_object(service: NormalizationService, uri: str) -> bytes:
    response = service.objects.get_object(*split_uri(uri))
    try:
        return response.read()
    finally:
        response.close()
        response.release_conn()


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_silver_record_traces_to_bronze_and_reruns_do_no_work(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    data = (FIXTURES / "article.md").read_bytes()
    ingested = upload(ingestion, "article.md", data)
    result = normalization.normalize(ingested.document_id)
    assert (result.outcome, result.attempts, result.parser_version) == ("created", 1, "markdown@1")
    assert result.version_id == ingested.version_id

    [record] = normalization.normalizations(ingested.document_id)
    document = normalization.get_normalized(record.normalization_id)
    assert record.normalization_id == result.normalization_id == document.normalization_id
    assert (document.version_id, document.content_sha256) == (
        ingested.version_id,
        hashlib.sha256(data).hexdigest(),
    )
    assert document.title == record.title == "RAGForge Field Guide"
    assert record.char_count == len(document.text)
    assert hashlib.sha256(read_object(normalization, record.storage_uri)).hexdigest() == (
        record.artifact_sha256
    )
    [version] = ingestion.versions(ingested.document_id)
    assert read_object(normalization, version.storage_uri) == data  # Bronze is untouched
    with normalization.engine.connect() as connection:
        edge = connection.execute(
            text(
                "SELECT parent_type, parent_id, child_type, child_id, transformation "
                "FROM lineage_edges"
            )
        ).one()
    assert tuple(edge) == (
        "document_version",
        str(ingested.version_id),
        "normalized_document",
        str(record.normalization_id),
        "normalization:markdown@1",
    )
    assert [tuple(row) for row in attempts(normalization, result.run_id)] == [
        (1, "succeeded", "created", None, len(data), "succeeded")
    ]

    objects = normalization.objects
    with (
        patch.object(objects, "get_object", wraps=objects.get_object) as get,
        patch.object(objects, "put_object", wraps=objects.put_object) as put,
    ):
        rerun = normalization.normalize(ingested.document_id)
        get.assert_not_called()
        put.assert_not_called()
    assert (rerun.outcome, rerun.normalization_id) == ("unchanged", result.normalization_id)
    assert rerun.run_id != result.run_id
    assert [tuple(row)[2:5] for row in attempts(normalization, rerun.run_id)] == [
        ("unchanged", None, 0)
    ]
    assert normalization.normalizations(ingested.document_id) == [record]


def test_selected_parser_and_historical_version_create_parallel_outputs(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    first = upload(ingestion, "guide.md", b"# Guide\n\n*Version one*\n")
    default = normalization.normalize(first.document_id)
    as_text = normalization.normalize(first.document_id, parser="text@1")
    assert as_text.outcome == "created"
    assert as_text.fingerprint != default.fingerprint
    assert as_text.normalization_id != default.normalization_id
    texts = {
        r.parser_version: normalization.get_normalized(r.normalization_id).text
        for r in normalization.normalizations(first.document_id)
    }
    assert texts == {"markdown@1": "Guide\n\nVersion one", "text@1": "# Guide\n\n*Version one*"}

    second = upload(ingestion, "guide.md", b"# Guide\n\nVersion two\n")
    assert second.version_id != first.version_id
    assert normalization.normalize(first.document_id).version_id == second.version_id
    historical = normalization.normalize(first.document_id, first.version_id, "text")
    assert (historical.outcome, historical.normalization_id) == (
        "unchanged",
        as_text.normalization_id,
    )
    records = normalization.normalizations(first.document_id)
    assert sorted((r.version_id == first.version_id, r.parser_version) for r in records) == [
        (False, "markdown@1"),
        (True, "markdown@1"),
        (True, "text@1"),
    ]


def test_invalid_documents_are_quarantined_once_and_remediated_by_reprocessing(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    labels = {"stage": "normalization", "rule": "non_empty_text"}
    before = metric("ragforge_quarantined_total", **labels)
    ingested = upload(ingestion, "draft.md", b"<!-- draft: notes 2026 -->\n")
    result = normalization.normalize(ingested.document_id)
    assert result.outcome == "quarantined"
    assert result.normalization_id is None and result.quarantine_id is not None
    [record] = normalization.quarantine(ingested.document_id)
    assert (record.quarantine_id, record.run_id, record.stage) == (
        result.quarantine_id,
        result.run_id,
        "normalization",
    )
    assert (record.document_id, record.version_id, record.fingerprint) == (
        ingested.document_id,
        ingested.version_id,
        result.fingerprint,
    )
    assert record.reason == "document has no extractable text"
    assert [v.rule for v in record.violations] == ["non_empty_text"]
    assert [tuple(row)[1:3] for row in attempts(normalization, result.run_id)] == [
        ("succeeded", "quarantined")
    ]

    with patch.object(normalization.objects, "get_object") as get:
        again = normalization.normalize(ingested.document_id)
        get.assert_not_called()
    assert (again.outcome, again.quarantine_id) == ("quarantined", result.quarantine_id)
    assert normalization.quarantine(ingested.document_id) == [record]
    assert metric("ragforge_quarantined_total", **labels) == before + 1

    # Remediation: an explicitly selected parser version is a new configuration.
    remedied = normalization.normalize(ingested.document_id, parser="text")
    assert remedied.outcome == "created"
    document = normalization.get_normalized(remedied.normalization_id or uuid4())
    assert document.text == "<!-- draft: notes 2026 -->"
    assert normalization.quarantine(ingested.document_id) == [record]


def test_transient_failures_are_retried_with_durable_attempts(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "retry.txt", b"retryable text")
    original = normalization.objects.get_object
    calls = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        if len(calls) == 1:
            raise ProtocolError("connection reset by peer")
        return original(*args, **kwargs)

    retries = metric("ragforge_stage_retries_total", stage="normalization")
    with patch.object(normalization.objects, "get_object", side_effect=flaky):
        result = normalization.normalize(ingested.document_id)
    assert (result.outcome, result.attempts) == ("created", 2)
    assert [tuple(row) for row in attempts(normalization, result.run_id)] == [
        (1, "failed", "failed", "ProtocolError", None, "succeeded"),
        (2, "succeeded", "created", None, len(b"retryable text"), "succeeded"),
    ]
    assert metric("ragforge_stage_retries_total", stage="normalization") == retries + 1


def test_exhausted_retries_fail_the_run_with_exponential_backoff(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "down.txt", b"storage is down")
    delays: list[float] = []
    service = NormalizationService(
        normalization.engine,
        normalization.objects,
        normalization.settings.model_copy(update={"retry_backoff_seconds": 0.5}),
        sleep=delays.append,
    )
    with (
        patch.object(service.objects, "get_object", side_effect=ProtocolError("reset")),
        pytest.raises(ProtocolError),
    ):
        service.normalize(ingested.document_id)
    assert delays == [0.5, 1.0]
    with service.engine.connect() as connection:
        run = connection.scalar(
            text("SELECT run_id FROM stage_attempts WHERE stage='normalization'")
        )
    rows = attempts(service, run)
    assert [(row.attempt_number, row.status, row.run_status) for row in rows] == [
        (1, "failed", "failed"),
        (2, "failed", "failed"),
        (3, "failed", "failed"),
    ]
    assert service.normalizations(ingested.document_id) == []


def test_corrupted_bronze_object_fails_without_retry(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "tampered.txt", b"original bytes")
    [version] = ingestion.versions(ingested.document_id)
    bucket, key = split_uri(version.storage_uri)
    normalization.objects.put_object(bucket, key, BytesIO(b"altered bytes!"), 14)
    with pytest.raises(ArtifactIntegrityError, match="does not match"):
        normalization.normalize(ingested.document_id)
    with normalization.engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT count(*) OVER (), error_type, error_message FROM stage_attempts "
                "WHERE stage='normalization'"
            )
        ).one()
    assert row[0:2] == (1, "ArtifactIntegrityError")
    assert "does not match its recorded SHA-256" in row[2]
    assert normalization.normalizations(ingested.document_id) == []


def test_commit_failure_leaves_no_record_and_retry_reuses_silver_object(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "commit.md", b"# Commit\n\nbody")
    objects = normalization.objects
    original_put = objects.put_object

    def fail_commit(connection: object) -> None:
        raise RuntimeError("injected transaction commit failure")

    def put_then_break_commit(*args: Any, **kwargs: Any) -> Any:
        written = original_put(*args, **kwargs)
        event.listen(normalization.engine, "commit", fail_commit, once=True)
        return written

    with (
        patch.object(objects, "put_object", side_effect=put_then_break_commit),
        pytest.raises(RuntimeError, match="commit failure"),
    ):
        normalization.normalize(ingested.document_id)
    assert normalization.normalizations(ingested.document_id) == []
    with patch.object(objects, "put_object", wraps=objects.put_object) as put:
        result = normalization.normalize(ingested.document_id)
        put.assert_not_called()  # the deterministic orphan matches and is adopted
    assert result.outcome == "created"
    assert normalization.get_normalized(result.normalization_id or uuid4()).text == "Commit\n\nbody"


def test_concurrent_requests_create_one_output(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "concurrent.txt", b"same input " * 5000)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(normalization.normalize, [ingested.document_id] * 4))
    assert sorted(result.outcome for result in results) == ["created"] + ["unchanged"] * 3
    assert len({result.normalization_id for result in results}) == 1
    assert len(normalization.normalizations(ingested.document_id)) == 1
    silver = normalization.settings.silver_bucket
    assert len(list(normalization.objects.list_objects(silver, recursive=True))) == 1


def test_request_errors_record_no_runs(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "errors.md", b"# Errors")
    with normalization.engine.connect() as connection:
        runs_before = connection.scalar(text("SELECT count(*) FROM pipeline_runs"))
    with pytest.raises(NotFoundError, match="Document not found"):
        normalization.normalize(uuid4())
    with pytest.raises(NotFoundError, match="Version not found"):
        normalization.normalize(ingested.document_id, uuid4())
    with pytest.raises(ValueError, match="unknown parser"):
        normalization.normalize(ingested.document_id, parser="nope")
    with pytest.raises(ValueError, match="does not support text/markdown"):
        normalization.normalize(ingested.document_id, parser="pdf")
    ingestion.delete_document(ingested.document_id)
    with pytest.raises(ConflictError, match="deleted"):
        normalization.normalize(ingested.document_id)
    with normalization.engine.connect() as connection:
        assert connection.scalar(text("SELECT count(*) FROM pipeline_runs")) == runs_before


def test_api_reprocess_inspect_and_errors(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    correlation = str(uuid4())
    with TestClient(create_app(ingestion, normalization)) as client:
        report = (FIXTURES / "report.pdf").read_bytes()
        document = client.post("/documents", files={"file": ("report.pdf", report)}).json()
        reprocessed = client.post(
            f"/documents/{document['document_id']}/reprocess",
            headers={"X-Correlation-ID": correlation},
        )
        assert reprocessed.status_code == 200, reprocessed.text
        body = reprocessed.json()
        assert (body["outcome"], body["correlation_id"]) == ("created", correlation)
        [record] = client.get(f"/documents/{document['document_id']}/normalizations").json()
        silver = client.get(f"/normalizations/{record['normalization_id']}").json()
        assert [span["label"] for span in silver["source_spans"]] == ["1", "3"]
        assert silver["title"] == "Quarterly Report Q3"
        again = client.post(f"/documents/{document['document_id']}/reprocess", json={})
        assert again.json()["outcome"] == "unchanged"

        empty = client.post("/documents", files={"file": ("empty.txt", b"")}).json()
        quarantined = client.post(f"/documents/{empty['document_id']}/reprocess").json()
        assert quarantined["outcome"] == "quarantined"
        [held] = client.get(f"/documents/{empty['document_id']}/quarantine").json()
        assert held["quarantine_id"] == quarantined["quarantine_id"]
        assert "ragforge_quarantined_total" in client.get("/metrics").text
        assert {p["parser"] for p in client.get("/parsers").json()} == {
            "html@1",
            "markdown@1",
            "pdf@1",
            "text@1",
        }

        doc = document["document_id"]
        checks = [
            (client.post(f"/documents/{doc}/reprocess", json={"parser": "text"}), 422),
            (client.post(f"/documents/{doc}/reprocess", json={"parser": "Bad!"}), 422),
            (client.post(f"/documents/{doc}/reprocess", json={"version_id": str(uuid4())}), 404),
            (client.post(f"/documents/{uuid4()}/reprocess"), 404),
            (client.get(f"/documents/{uuid4()}/normalizations"), 404),
            (client.get(f"/normalizations/{uuid4()}"), 404),
        ]
        for response, status in checks:
            assert response.status_code == status, response.text
        assert checks[2][0].json() == {"detail": "Version not found"}
        assert checks[5][0].json() == {"detail": "Normalization not found"}
        client.delete(f"/documents/{doc}")
        assert client.post(f"/documents/{doc}/reprocess").status_code == 409


def test_cli_reprocess_and_parsers(
    ingestion: IngestionService, normalization: NormalizationService
) -> None:
    ingested = upload(ingestion, "cli.txt", b"command line")
    runner = CliRunner()
    with patch("ragforge.cli.NormalizationService.from_settings", return_value=normalization):
        created = runner.invoke(app, ["reprocess", str(ingested.document_id), "--parser", "text"])
        missing = runner.invoke(app, ["reprocess", str(uuid4())])
    assert created.exit_code == 0, created.output
    assert '"outcome":"created"' in created.output
    assert missing.exit_code == 2
    assert "Document not found" in missing.output
    listed = runner.invoke(app, ["parsers"])
    assert listed.exit_code == 0 and len(listed.output.strip().splitlines()) == 4
