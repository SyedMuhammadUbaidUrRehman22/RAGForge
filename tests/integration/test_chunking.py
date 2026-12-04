"""M3 acceptance: Gold chunk sets, parallel configurations, quarantine, retries, and integrity."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
from ragforge.domain.contracts import Violation
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import configuration_fingerprint
from ragforge.ingestion.service import IngestionService, upload_uri
from ragforge.processing.chunking import DEFAULT_CHUNK_RULES, ChunkSetCandidate, chunks_digest
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationResult, NormalizationService
from ragforge.processing.validation import Rule, RuleSet
from ragforge.storage.objects import split_uri

pytestmark = pytest.mark.integration
FIXTURES = Path(__file__).parents[1] / "fixtures"
PROSE = (FIXTURES / "chunking" / "prose.txt").read_bytes()


def silver(
    ingestion: IngestionService,
    normalization: NormalizationService,
    name: str,
    data: bytes,
    parser: str | None = None,
) -> NormalizationResult:
    ingested = ingestion.ingest(BytesIO(data), "upload", upload_uri(name), name)
    result = normalization.normalize(ingested.document_id, parser=parser)
    assert result.normalization_id is not None, result
    return result


def nid(result: NormalizationResult) -> UUID:
    assert result.normalization_id is not None
    return result.normalization_id


def attempts(service: ChunkingService, run: UUID) -> list[Row[Any]]:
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


def count(service: ChunkingService, table: str) -> int:
    with service.engine.connect() as connection:
        return int(connection.scalar(text(f"SELECT count(*) FROM {table}")) or 0)


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@dataclass(frozen=True)
class MaxChunks(Rule[ChunkSetCandidate]):
    """A stricter, deployment-specific rule composed onto the defaults."""

    name = "max_chunks"
    limit: int = 2

    def check(self, candidate: ChunkSetCandidate) -> Violation | None:
        if len(candidate.spans) <= self.limit:
            return None
        return Violation(rule=self.name, message=f"more than {self.limit} chunks")


def test_chunk_set_traces_to_silver_and_reruns_do_no_work(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "prose.txt", PROSE)
    before = metric("ragforge_chunks_created_total", chunker="recursive@1")
    result = chunking.chunk(nid(source), chunk_size=32, overlap=8)
    assert (result.outcome, result.attempts, result.chunker_version) == (
        "created",
        1,
        "recursive@1",
    )
    assert (result.document_id, result.version_id) == (source.document_id, source.version_id)
    assert result.chunk_set_id is not None and result.chunk_count is not None

    record = chunking.chunk_set(result.chunk_set_id)
    chunks = chunking.chunks(result.chunk_set_id, limit=1000)
    document = normalization.get_normalized(nid(source))
    assert len(chunks) == record.chunk_count == result.chunk_count > 3
    assert (record.chunk_size, record.overlap, record.fingerprint) == (32, 8, result.fingerprint)
    assert (record.run_id, record.tokenizer_version) == (result.run_id, "words@1")
    for index, chunk in enumerate(chunks):
        assert chunk.chunk_index == index
        assert chunk.text == document.text[chunk.start_offset : chunk.end_offset]
        assert (chunk.normalization_id, chunk.version_id) == (nid(source), source.version_id)
    # Rows read back from PostgreSQL reproduce the digest computed before writing.
    assert chunks_digest(tuple(chunks)) == record.chunks_sha256
    assert sum(chunk.token_count for chunk in chunks) == record.token_count
    assert chunking.get_chunk(chunks[1].chunk_id) == chunks[1]
    assert chunking.chunks(result.chunk_set_id, offset=1, limit=2) == chunks[1:3]
    assert metric("ragforge_chunks_created_total", chunker="recursive@1") == before + len(chunks)

    [configuration] = chunking.configurations()
    assert configuration.fingerprint == configuration_fingerprint(configuration.configuration)
    assert configuration.configuration["chunker"] == "recursive@1"
    with chunking.engine.connect() as connection:
        edges = connection.execute(
            text(
                "SELECT parent_type, parent_id, child_type, child_id, transformation "
                "FROM lineage_edges WHERE child_type = 'chunk_set'"
            )
        ).all()
    assert [tuple(edge) for edge in edges] == [
        (
            "normalized_document",
            str(nid(source)),
            "chunk_set",
            str(result.chunk_set_id),
            "chunking:recursive@1",
        )
    ]
    [attempt] = attempts(chunking, result.run_id)
    assert tuple(attempt)[:4] == (1, "succeeded", "created", None)
    assert attempt.byte_count > 0 and attempt.run_status == "succeeded"

    with patch.object(chunking.objects, "get_object", wraps=chunking.objects.get_object) as get:
        rerun = chunking.chunk(nid(source), chunk_size=32, overlap=8)
        get.assert_not_called()
    assert (rerun.outcome, rerun.chunk_set_id, rerun.chunk_count) == (
        "unchanged",
        result.chunk_set_id,
        result.chunk_count,
    )
    assert [tuple(row)[2:5] for row in attempts(chunking, rerun.run_id)] == [("unchanged", None, 0)]
    assert chunking.chunks(result.chunk_set_id, limit=1000) == chunks
    assert chunking.chunk_sets(nid(source)) == [record]


def test_configuration_changes_create_parallel_chunk_sets(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    markdown = silver(ingestion, normalization, "guide.md", PROSE)
    first = chunking.chunk(nid(markdown), chunk_size=32, overlap=8)
    assert first.chunk_set_id is not None
    original = chunking.chunks(first.chunk_set_id, limit=1000)

    others = [
        chunking.chunk(nid(markdown), "fixed", 32, 8),
        chunking.chunk(nid(markdown), "sentence@1", 32, 8),
        chunking.chunk(nid(markdown), chunk_size=48),
    ]
    assert [r.outcome for r in others] == ["created"] * 3
    assert len({first.fingerprint, *(r.fingerprint for r in others)}) == 4
    assert chunking.chunks(first.chunk_set_id, limit=1000) == original  # never overwritten
    assert len(chunking.chunk_sets(nid(markdown))) == 4
    assert len(chunking.configurations()) == 4

    # Another Silver artifact of the same version (a different parser) never collides.
    as_text = normalization.normalize(markdown.document_id, parser="text@1")
    parallel = chunking.chunk(nid(as_text), chunk_size=32, overlap=8)
    assert parallel.fingerprint == first.fingerprint
    assert parallel.chunk_set_id != first.chunk_set_id
    assert len(chunking.configurations()) == 4
    with chunking.engine.connect() as connection:
        distinct, total = connection.execute(
            text("SELECT count(DISTINCT chunk_id), count(*) FROM chunks")
        ).one()
    assert distinct == total == count(chunking, "chunks")


def test_rejected_chunk_sets_are_quarantined_once_and_remediated(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    strict = ChunkingService(
        chunking.engine,
        chunking.objects,
        chunking.settings,
        rules=DEFAULT_CHUNK_RULES + RuleSet((MaxChunks(),)),
    )
    source = silver(ingestion, normalization, "long.txt", PROSE)
    labels = {"stage": "chunking", "rule": "max_chunks"}
    before = metric("ragforge_quarantined_total", **labels)
    result = strict.chunk(nid(source), chunk_size=16, overlap=0)
    assert result.outcome == "quarantined"
    assert (result.chunk_set_id, result.chunk_count) == (None, None)
    held = [q for q in normalization.quarantine(source.document_id) if q.stage == "chunking"]
    assert [(q.quarantine_id, q.run_id, q.normalization_id) for q in held] == [
        (result.quarantine_id, result.run_id, nid(source))
    ]
    assert held[0].reason == "more than 2 chunks"
    assert [v.rule for v in held[0].violations] == ["max_chunks"]
    assert held[0].fingerprint == result.fingerprint
    assert [c.fingerprint for c in strict.configurations()] == [result.fingerprint]

    with patch.object(strict.objects, "get_object") as get:
        again = strict.chunk(nid(source), chunk_size=16, overlap=0)
        get.assert_not_called()
    assert (again.outcome, again.quarantine_id) == ("quarantined", result.quarantine_id)
    assert metric("ragforge_quarantined_total", **labels) == before + 1
    assert strict.chunk_sets(nid(source)) == []

    remedied = strict.chunk(nid(source), chunk_size=512)  # a new configuration
    assert (remedied.outcome, remedied.chunk_count) == ("created", 1)
    # The default rules accept the configuration the strict rules rejected.
    assert chunking.chunk(nid(source), chunk_size=16, overlap=0).outcome == "created"


def test_transient_failures_are_retried_and_exhaustion_fails_the_run(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "retry.txt", PROSE)
    original = chunking.objects.get_object
    calls: list[object] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        if len(calls) == 1:
            raise ProtocolError("connection reset by peer")
        return original(*args, **kwargs)

    retries = metric("ragforge_stage_retries_total", stage="chunking")
    with patch.object(chunking.objects, "get_object", side_effect=flaky):
        result = chunking.chunk(nid(source))
    assert (result.outcome, result.attempts) == ("created", 2)
    assert [tuple(row)[:4] for row in attempts(chunking, result.run_id)] == [
        (1, "failed", "failed", "ProtocolError"),
        (2, "succeeded", "created", None),
    ]
    assert metric("ragforge_stage_retries_total", stage="chunking") == retries + 1

    delays: list[float] = []
    service = ChunkingService(
        chunking.engine,
        chunking.objects,
        chunking.settings.model_copy(update={"retry_backoff_seconds": 0.5}),
        sleep=delays.append,
    )
    with (
        patch.object(service.objects, "get_object", side_effect=ProtocolError("reset")),
        pytest.raises(ProtocolError),
    ):
        service.chunk(nid(source), "fixed")
    assert delays == [0.5, 1.0]
    with service.engine.connect() as connection:
        statuses = connection.execute(
            text(
                "SELECT a.status, r.status FROM stage_attempts a JOIN pipeline_runs r "
                "USING (run_id) WHERE a.stage = 'chunking' AND a.run_id <> :run"
            ),
            {"run": result.run_id},
        ).all()
    assert [tuple(row) for row in statuses] == [("failed", "failed")] * 3
    assert len(service.chunk_sets(nid(source))) == 1


def test_corrupted_silver_artifact_fails_without_retry(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "tampered.txt", PROSE)
    [record] = normalization.normalizations(source.document_id)
    bucket, key = split_uri(record.storage_uri)
    chunking.objects.put_object(bucket, key, BytesIO(b"{}"), 2)
    with pytest.raises(ArtifactIntegrityError, match="does not match"):
        chunking.chunk(nid(source))
    with chunking.engine.connect() as connection:
        rows = connection.execute(
            text("SELECT error_type, error_message FROM stage_attempts WHERE stage='chunking'")
        ).all()
    assert len(rows) == 1 and rows[0][0] == "ArtifactIntegrityError"
    assert "does not match its recorded SHA-256" in rows[0][1]
    assert count(chunking, "chunk_sets") == 0


def test_commit_failure_leaves_no_chunks_and_a_retry_succeeds(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "commit.txt", PROSE)
    original_store = ChunkingService._store

    def fail_commit(connection: object) -> None:
        raise RuntimeError("injected transaction commit failure")

    def store_then_break_commit(*args: Any) -> None:
        original_store(*args)
        event.listen(chunking.engine, "commit", fail_commit, once=True)

    with (
        patch.object(ChunkingService, "_store", side_effect=store_then_break_commit),
        pytest.raises(RuntimeError, match="commit failure"),
    ):
        chunking.chunk(nid(source))
    assert (count(chunking, "chunk_sets"), count(chunking, "chunks")) == (0, 0)
    assert count(chunking, "chunking_configurations") == 0  # same transaction
    result = chunking.chunk(nid(source))
    assert result.outcome == "created" and count(chunking, "chunks") == result.chunk_count


def test_concurrent_requests_create_one_chunk_set(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "concurrent.txt", PROSE * 40)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: chunking.chunk(nid(source), "sentence"), range(4)))
    assert sorted(r.outcome for r in results) == ["created"] + ["unchanged"] * 3
    assert len({r.chunk_set_id for r in results}) == 1
    assert count(chunking, "chunk_sets") == 1
    assert count(chunking, "chunks") == results[0].chunk_count


def test_request_errors_record_no_runs(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "errors.txt", PROSE)
    runs_before = count(chunking, "pipeline_runs")
    with pytest.raises(NotFoundError, match="Normalization not found"):
        chunking.chunk(uuid4())
    with pytest.raises(ValueError, match="unknown chunker"):
        chunking.chunk(nid(source), "semantic")
    with pytest.raises(ValueError, match="overlap"):
        chunking.chunk(nid(source), chunk_size=64, overlap=40)
    with pytest.raises(ValueError, match="chunk_size"):
        chunking.chunk(nid(source), chunk_size=4)
    ingestion.delete_document(source.document_id)
    with pytest.raises(ConflictError, match="deleted"):
        chunking.chunk(nid(source))
    assert count(chunking, "pipeline_runs") == runs_before
    with pytest.raises(NotFoundError, match="Chunk set not found"):
        chunking.chunks(uuid4())
    with pytest.raises(NotFoundError, match="Chunk not found"):
        chunking.get_chunk(uuid4())
    with pytest.raises(NotFoundError, match="Normalization not found"):
        chunking.chunk_sets(uuid4())


def test_api_chunk_inspect_and_errors(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    correlation = str(uuid4())
    with TestClient(create_app(ingestion, normalization, chunking)) as client:
        document = client.post("/documents", files={"file": ("prose.txt", PROSE)}).json()
        doc = document["document_id"]
        normalization_id = client.post(f"/documents/{doc}/reprocess").json()["normalization_id"]
        response = client.post(
            f"/normalizations/{normalization_id}/chunk",
            json={"chunker": "sentence", "chunk_size": 32},
            headers={"X-Correlation-ID": correlation},
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["outcome"], body["correlation_id"], body["overlap"]) == (
            "created",
            correlation,
            4,
        )
        [record] = client.get(f"/normalizations/{normalization_id}/chunk-sets").json()
        assert record == client.get(f"/chunk-sets/{body['chunk_set_id']}").json()
        assert record["chunker_version"] == "sentence@1"
        page = client.get(f"/chunk-sets/{body['chunk_set_id']}/chunks?offset=2&limit=2").json()
        assert [chunk["chunk_index"] for chunk in page] == [2, 3]
        assert client.get(f"/chunks/{page[0]['chunk_id']}").json() == page[0]
        default = client.post(f"/normalizations/{normalization_id}/chunk").json()
        assert (default["chunker_version"], default["chunk_size"]) == ("recursive@1", 256)
        assert client.post(f"/normalizations/{normalization_id}/chunk", json={}).json()[
            "outcome"
        ] == ("unchanged")
        assert [c["default"] for c in client.get("/chunkers").json()] == [False, True, False]
        assert len(client.get("/chunking/configurations").json()) == 2
        assert "ragforge_chunks_created_total" in client.get("/metrics").text

        chunk_url = f"/normalizations/{normalization_id}/chunk"
        checks = [
            (client.post(chunk_url, json={"chunker": "Bad!"}), 422),
            (client.post(chunk_url, json={"chunker": "semantic"}), 422),
            (client.post(chunk_url, json={"chunk_size": 4}), 422),
            (client.post(chunk_url, json={"chunk_size": 64, "overlap": 40}), 422),
            (client.post(f"/normalizations/{uuid4()}/chunk"), 404),
            (client.get(f"/normalizations/{uuid4()}/chunk-sets"), 404),
            (client.get(f"/chunk-sets/{uuid4()}"), 404),
            (client.get(f"/chunk-sets/{uuid4()}/chunks"), 404),
            (client.get(f"/chunk-sets/{body['chunk_set_id']}/chunks?limit=0"), 422),
            (client.get(f"/chunks/{uuid4()}"), 404),
        ]
        for response, status in checks:
            assert response.status_code == status, response.text
        assert checks[1][0].json() == {"detail": "unknown chunker semantic"}
        assert checks[6][0].json() == {"detail": "Chunk set not found"}
        client.delete(f"/documents/{doc}")
        assert client.post(chunk_url).status_code == 409


def test_cli_chunk(
    ingestion: IngestionService, normalization: NormalizationService, chunking: ChunkingService
) -> None:
    source = silver(ingestion, normalization, "cli.txt", PROSE)
    runner = CliRunner()
    with patch("ragforge.cli.ChunkingService.from_settings", return_value=chunking):
        created = runner.invoke(
            app, ["chunk", str(nid(source)), "--chunker", "fixed", "--chunk-size", "32"]
        )
        missing = runner.invoke(app, ["chunk", str(uuid4())])
        invalid = runner.invoke(app, ["chunk", str(nid(source)), "--overlap", "200"])
    assert created.exit_code == 0, created.output
    assert (
        '"outcome":"created"' in created.output and '"chunker_version":"fixed@1"' in created.output
    )
    assert missing.exit_code == 2 and "Normalization not found" in missing.output
    assert invalid.exit_code == 2 and "overlap" in invalid.output
