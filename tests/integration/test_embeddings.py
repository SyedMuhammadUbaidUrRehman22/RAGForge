"""M4 acceptance: incremental embedding sets, quarantine, retries, integrity, and indexing."""

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from sqlalchemy import event, text
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import configuration_fingerprint
from ragforge.embeddings import HashingEmbedder, default_registry, vectors, vectors_digest
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService, upload_uri
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService

pytestmark = pytest.mark.integration
PROSE = (Path(__file__).parents[1] / "fixtures" / "chunking" / "prose.txt").read_bytes()


def chunk_set(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    name: str,
    data: bytes,
    chunk_size: int = 32,
) -> UUID:
    ingested = ingestion.ingest(BytesIO(data), "upload", upload_uri(name), name)
    normalized = normalization.normalize(ingested.document_id)
    assert normalized.normalization_id is not None, normalized
    result = chunking.chunk(normalized.normalization_id, chunk_size=chunk_size, overlap=4)
    assert result.chunk_set_id is not None, result
    return result.chunk_set_id


def count(service: EmbeddingService | IndexingService, table: str, where: str = "TRUE") -> int:
    with service.engine.connect() as connection:
        return int(connection.scalar(text(f"SELECT count(*) FROM {table} WHERE {where}")) or 0)


def attempts(service: EmbeddingService | IndexingService, run: UUID) -> list[tuple[Any, ...]]:
    with service.engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT attempt_number, status, outcome, error_type FROM stage_attempts "
                "WHERE run_id = :run ORDER BY attempt_number"
            ),
            {"run": run},
        )
        return [tuple(row) for row in rows]


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


class LimitedModel(HashingEmbedder):
    """Declares a small input limit, as subword models do."""

    def __init__(self, limit: int) -> None:
        super().__init__(dimension=32)
        self.name = "limited"
        self.limit = limit

    @property
    def max_input_tokens(self) -> int | None:
        return self.limit


class BrokenModel(HashingEmbedder):
    """Returns a NaN in every vector."""

    def __init__(self) -> None:
        super().__init__(dimension=16)
        self.name = "broken"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[math.nan] + vector[1:] for vector in super().embed_documents(texts)]


def service_with(embedding: EmbeddingService, *models_: HashingEmbedder) -> EmbeddingService:
    registry = default_registry()
    for model in models_:
        registry.register(model)
    return EmbeddingService(embedding.engine, embedding.settings, registry)


def test_embedding_set_traces_to_chunks_and_reruns_do_no_work(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "prose.txt", PROSE)
    generated = metric("ragforge_embeddings_total", model="hashing@1", source="generated")
    result = embedding.embed(source)
    assert (result.outcome, result.attempts, result.model, result.dimension) == (
        "created",
        1,
        "hashing@1",
        384,
    )
    assert result.embedding_set_id is not None and result.vector_count is not None
    chunks = chunking.chunks(source, limit=1000)
    assert result.vector_count == result.new_vector_count == len(chunks) > 3

    record = embedding.embedding_set(result.embedding_set_id)
    assert (record.chunk_set_id, record.run_id, record.fingerprint) == (
        source,
        result.run_id,
        result.fingerprint,
    )
    stored = embedding.vectors(result.embedding_set_id, limit=1000)
    model = HashingEmbedder()
    for chunk, vector in zip(chunks, stored, strict=True):
        assert (vector.chunk_id, vector.chunk_index) == (chunk.chunk_id, chunk.chunk_index)
        # The stored vector is the model's output rounded to float32.
        expected = vectors.unpack(vectors.pack(model.embed_documents([chunk.text])[0]))
        assert vector.vector == expected
        assert vector.vector_sha256 == vectors.digest(vectors.pack(expected))
    assert record.vectors_sha256 == vectors_digest([(v.chunk_id, v.vector_sha256) for v in stored])
    assert embedding.vectors(result.embedding_set_id, offset=1, limit=2) == stored[1:3]
    assert metric("ragforge_embeddings_total", model="hashing@1", source="generated") == (
        generated + len(chunks)
    )

    [registered] = embedding.models()
    assert (registered.model_id, registered.model, registered.dimension) == (
        result.model_id,
        "hashing@1",
        384,
    )
    assert registered.fingerprint == configuration_fingerprint(registered.configuration)
    with embedding.engine.connect() as connection:
        edges = connection.execute(
            text(
                "SELECT parent_id, child_id, transformation FROM lineage_edges "
                "WHERE child_type = 'embedding_set'"
            )
        ).all()
    assert [tuple(e) for e in edges] == [
        (str(source), str(result.embedding_set_id), "embedding:hashing@1")
    ]

    with patch.object(EmbeddingService, "_read_chunks") as read:
        rerun = embedding.embed(source, "hashing@1")
        read.assert_not_called()
    assert (rerun.outcome, rerun.embedding_set_id) == ("unchanged", result.embedding_set_id)
    assert attempts(embedding, rerun.run_id) == [(1, "succeeded", "unchanged", None)]
    assert embedding.embedding_sets(source) == [record]


def test_new_versions_and_parallel_chunk_sets_reuse_stored_vectors(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    first = embedding.embed(chunk_set(ingestion, normalization, chunking, "notes.txt", PROSE))
    assert first.vector_count is not None
    reused = metric("ragforge_embeddings_total", model="hashing@1", source="reused")

    # A new version that appends a paragraph shares every earlier chunk's text.
    appended = PROSE + b"\n\nA closing paragraph describes incremental embedding.\n"
    second_set = chunk_set(ingestion, normalization, chunking, "notes.txt", appended)
    second = embedding.embed(second_set)
    assert second.outcome == "created" and second.version_id != first.version_id
    assert second.vector_count is not None and second.new_vector_count is not None
    assert 0 < second.new_vector_count < first.vector_count <= second.vector_count
    reused_now = second.vector_count - second.new_vector_count
    assert metric("ragforge_embeddings_total", model="hashing@1", source="reused") == (
        reused + reused_now
    )
    # Every distinct chunk text is stored once per model.
    with embedding.engine.connect() as connection:
        distinct = connection.scalar(text("SELECT count(DISTINCT text_sha256) FROM chunks"))
    assert count(embedding, "embedding_vectors") == distinct

    # The same chunk set under another model is a parallel embedding set.
    small = HashingEmbedder(dimension=64)
    small.name = "hashing-small"
    parallel = service_with(embedding, small).embed(second_set, "hashing-small")
    assert parallel.outcome == "created" and parallel.dimension == 64
    assert parallel.new_vector_count == parallel.vector_count  # vectors are per model
    assert len(embedding.embedding_sets(second_set)) == 2
    assert {m.model for m in embedding.models()} == {"hashing@1", "hashing-small@1"}


def test_generation_requests_only_missing_texts(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    embedding.embed(chunk_set(ingestion, normalization, chunking, "a.txt", PROSE))
    other = chunk_set(ingestion, normalization, chunking, "b.txt", PROSE)  # same text, new doc
    model = embedding.registry.resolve()
    with patch.object(model, "embed_documents", wraps=model.embed_documents) as embed:
        result = embedding.embed(other)
    assert result.outcome == "created" and result.new_vector_count == 0
    embed.assert_not_called()


def test_rejected_embedding_sets_are_quarantined_once(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "long.txt", PROSE)
    service = service_with(embedding, LimitedModel(limit=8), BrokenModel())
    before = metric("ragforge_quarantined_total", stage="embedding", rule="input_tokens")
    limited = service.embed(source, "limited")
    assert limited.outcome == "quarantined" and limited.embedding_set_id is None
    held = [q for q in normalization.quarantine(limited.document_id) if q.stage == "embedding"]
    assert [(q.quarantine_id, q.chunk_set_id, q.fingerprint) for q in held] == [
        (limited.quarantine_id, source, limited.fingerprint)
    ]
    assert [v.rule for v in held[0].violations] == ["input_tokens"]
    assert held[0].violations[0].details["limit"] == 8

    with patch.object(EmbeddingService, "_read_chunks") as read:
        again = service.embed(source, "limited")
        read.assert_not_called()
    assert (again.outcome, again.quarantine_id) == ("quarantined", limited.quarantine_id)
    assert metric("ragforge_quarantined_total", stage="embedding", rule="input_tokens") == (
        before + 1
    )

    broken = service.embed(source, "broken")
    assert broken.outcome == "quarantined"
    rules = {
        v.rule
        for q in normalization.quarantine(limited.document_id)
        if q.quarantine_id == broken.quarantine_id
        for v in q.violations
    }
    assert rules == {"finite"}
    assert count(embedding, "embedding_vectors") == 0 and count(embedding, "embedding_sets") == 0

    # A model whose limit fits is a new configuration that succeeds.
    assert service.embed(source).outcome == "created"


def test_transient_failures_are_retried(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "retry.txt", PROSE)
    model = embedding.registry.resolve()
    original = model.embed_documents
    calls: list[int] = []

    def flaky(texts: Sequence[str]) -> list[list[float]]:
        calls.append(len(texts))
        if len(calls) == 1:
            raise ConnectionError("model server reset the connection")
        return original(texts)

    with patch.object(model, "embed_documents", side_effect=flaky):
        result = embedding.embed(source)
    assert (result.outcome, result.attempts) == ("created", 2)
    assert attempts(embedding, result.run_id) == [
        (1, "failed", "failed", "ConnectionError"),
        (2, "succeeded", "created", None),
    ]

    # A model defect is not retried and records no partial output.
    other = chunk_set(ingestion, normalization, chunking, "defect.txt", PROSE + b"\n\nMore.\n")
    with (
        patch.object(model, "embed_documents", return_value=[]),
        pytest.raises(RuntimeError, match="returned 0 vectors"),
    ):
        embedding.embed(other)
    assert embedding.embedding_sets(other) == []


def test_tampered_chunks_and_vectors_fail_without_retry(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "tampered.txt", PROSE)
    first = embedding.embed(source)
    with embedding.engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE embedding_vectors SET vector = set_byte(vector, 0, get_byte(vector, 0) # 1)"
            )
        )
    with pytest.raises(ArtifactIntegrityError, match="does not match its SHA-256"):
        embedding.vectors(first.embedding_set_id or uuid4())
    other = chunk_set(ingestion, normalization, chunking, "copy.txt", PROSE)
    with pytest.raises(ArtifactIntegrityError, match="does not match its SHA-256"):
        embedding.embed(other)

    with embedding.engine.begin() as connection:
        connection.execute(
            text(
                "UPDATE chunks SET text = upper(text) WHERE chunk_set_id = :id AND chunk_index = 0"
            ),
            {"id": other},
        )
    with pytest.raises(ArtifactIntegrityError, match="recorded digest"):
        embedding.embed(other)
    with embedding.engine.connect() as connection:
        rows = connection.execute(
            text(
                "SELECT count(*), max(attempt_number) FROM stage_attempts WHERE stage='embedding' "
                "AND status = 'failed'"
            )
        ).one()
    assert tuple(rows) == (2, 1)
    assert embedding.embedding_sets(other) == []


def test_commit_failure_leaves_no_vectors_and_a_retry_succeeds(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "commit.txt", PROSE)
    original_store = EmbeddingService._store

    def fail_commit(connection: object) -> None:
        raise RuntimeError("injected transaction commit failure")

    def store_then_break_commit(*args: Any) -> None:
        original_store(*args)
        event.listen(embedding.engine, "commit", fail_commit, once=True)

    with (
        patch.object(EmbeddingService, "_store", side_effect=store_then_break_commit),
        pytest.raises(RuntimeError, match="commit failure"),
    ):
        embedding.embed(source)
    for table in ("embedding_sets", "embedding_vectors", "embedding_models"):
        assert count(embedding, table) == 0, table
    result = embedding.embed(source)
    assert result.outcome == "created" and result.new_vector_count == result.vector_count


def test_concurrent_requests_create_one_embedding_set(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "concurrent.txt", PROSE * 20)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: embedding.embed(source), range(4)))
    assert sorted(r.outcome for r in results) == ["created"] + ["unchanged"] * 3
    assert len({r.embedding_set_id for r in results}) == 1
    assert count(embedding, "embedding_sets") == 1


def test_request_errors_record_no_runs(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "errors.txt", PROSE)
    runs = count(embedding, "pipeline_runs")
    with pytest.raises(NotFoundError, match="Chunk set not found"):
        embedding.embed(uuid4())
    with pytest.raises(ValueError, match="unknown embedding model"):
        embedding.embed(source, "missing")
    document = chunking.chunk_set(source).document_id
    ingestion.delete_document(document)
    with pytest.raises(ConflictError, match="deleted"):
        embedding.embed(source)
    assert count(embedding, "pipeline_runs") == runs
    for call in (
        lambda: embedding.embedding_set(uuid4()),
        lambda: embedding.embedding_sets(uuid4()),
        lambda: embedding.vectors(uuid4()),
    ):
        with pytest.raises(NotFoundError):
            call()


def test_api_embed_inspect_and_errors(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "api.txt", PROSE)
    services = (ingestion, normalization, chunking, embedding, indexing)
    with TestClient(create_app(*services)) as client:
        response = client.post(f"/chunk-sets/{source}/embed", json={"model": "hashing"})
        assert response.status_code == 200, response.text
        body = response.json()
        assert (body["outcome"], body["model"]) == ("created", "hashing@1")
        embedding_set_id = body["embedding_set_id"]
        [record] = client.get(f"/chunk-sets/{source}/embedding-sets").json()
        assert record == client.get(f"/embedding-sets/{embedding_set_id}").json()
        page = client.get(f"/embedding-sets/{embedding_set_id}/vectors?offset=1&limit=2").json()
        assert [v["chunk_index"] for v in page] == [1, 2] and len(page[0]["vector"]) == 384
        assert client.post(f"/chunk-sets/{source}/embed").json()["outcome"] == "unchanged"
        assert [m["model"] for m in client.get("/embedders").json()] == [
            "hashing@1",
            "subword-hashing@1",
        ]
        assert [m["model_id"] for m in client.get("/embedding/models").json()] == [body["model_id"]]
        indexed = client.post(f"/embedding-sets/{embedding_set_id}/index").json()
        assert (indexed["outcome"], indexed["point_count"]) == ("created", body["vector_count"])
        forced = client.post(f"/embedding-sets/{embedding_set_id}/index", json={"force": True})
        assert forced.json()["outcome"] == "created"
        assert "ragforge_embeddings_total" in client.get("/metrics").text

        checks = [
            (client.post(f"/chunk-sets/{source}/embed", json={"model": "Bad!"}), 422),
            (client.post(f"/chunk-sets/{source}/embed", json={"model": "missing"}), 422),
            (client.post(f"/chunk-sets/{uuid4()}/embed"), 404),
            (client.get(f"/chunk-sets/{uuid4()}/embedding-sets"), 404),
            (client.get(f"/embedding-sets/{uuid4()}"), 404),
            (client.get(f"/embedding-sets/{uuid4()}/vectors"), 404),
            (client.get(f"/embedding-sets/{embedding_set_id}/vectors?limit=0"), 422),
            (client.post(f"/embedding-sets/{uuid4()}/index"), 404),
        ]
        for response, status in checks:
            assert response.status_code == status, response.text
        assert checks[1][0].json() == {"detail": "unknown embedding model missing"}
        assert checks[4][0].json() == {"detail": "Embedding set not found"}
        client.delete(f"/documents/{body['document_id']}")
        assert client.post(f"/chunk-sets/{source}/embed").status_code == 409
        assert client.post(f"/embedding-sets/{embedding_set_id}/index").status_code == 409


def test_cli_embed_and_index(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "cli.txt", PROSE)
    runner = CliRunner()
    with patch("ragforge.cli.EmbeddingService.from_settings", return_value=embedding):
        created = runner.invoke(app, ["embed", str(source), "--model", "hashing@1"])
        missing = runner.invoke(app, ["embed", str(uuid4())])
        invalid = runner.invoke(app, ["embed", str(source), "--model", "nope"])
    assert created.exit_code == 0, created.output
    assert '"outcome":"created"' in created.output and '"model":"hashing@1"' in created.output
    assert missing.exit_code == 2 and "Chunk set not found" in missing.output
    assert invalid.exit_code == 2 and "unknown embedding model" in invalid.output
    [record] = embedding.embedding_sets(source)
    client = indexing.client
    with (
        patch("ragforge.cli.IndexingService.from_settings", return_value=indexing),
        patch.object(client, "close"),
    ):
        indexed = runner.invoke(app, ["index", str(record.embedding_set_id)])
        again = runner.invoke(app, ["index", str(record.embedding_set_id)])
    assert indexed.exit_code == 0 and '"outcome":"created"' in indexed.output, indexed.output
    assert '"outcome":"unchanged"' in again.output
    listed = runner.invoke(app, ["embedders"])
    assert listed.exit_code == 0 and '"model":"hashing@1"' in listed.output


# Indexing --------------------------------------------------------------------


def test_index_is_idempotent_self_healing_and_searchable(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "index.txt", PROSE)
    embedded = embedding.embed(source)
    assert embedded.embedding_set_id is not None and embedded.vector_count is not None
    points = metric("ragforge_vector_points_indexed_total", model="hashing@1")
    result = indexing.index(embedded.embedding_set_id)
    assert (result.outcome, result.point_count, result.attempts) == (
        "created",
        embedded.vector_count,
        1,
    )
    client: QdrantClient = indexing.client
    collection = client.get_collection(result.collection)
    assert collection.points_count == embedded.vector_count
    assert metric("ragforge_vector_points_indexed_total", model="hashing@1") == (
        points + embedded.vector_count
    )

    # Point IDs are chunk IDs; payloads carry provenance, not text.
    chunks = chunking.chunks(source, limit=1000)
    [point] = client.retrieve(result.collection, [str(chunks[2].chunk_id)], with_vectors=True)
    assert point.payload is not None
    assert point.payload["chunk_index"] == 2 and point.payload["source"] == "upload"
    assert point.payload["document_id"] == str(embedded.document_id)
    assert point.payload["model"] == "hashing@1" and "text" not in point.payload
    stored = embedding.vectors(embedded.embedding_set_id, offset=2, limit=1)[0].vector
    assert point.vector == pytest.approx(stored)

    # The nearest neighbour of a chunk's own query vector is that chunk.
    query = HashingEmbedder().embed_query(chunks[3].text)
    [hit] = client.query_points(result.collection, query=query, limit=1).points
    assert hit.id == str(chunks[3].chunk_id)

    with patch.object(client, "upsert") as upsert:
        again = indexing.index(embedded.embedding_set_id)
        upsert.assert_not_called()
    assert again.outcome == "unchanged"

    # A lost point is restored from PostgreSQL, the source of truth.
    client.delete(
        result.collection, points_selector=models.PointIdsList(points=[str(chunks[0].chunk_id)])
    )
    healed = indexing.index(embedded.embedding_set_id)
    assert healed.outcome == "created"
    assert client.get_collection(result.collection).points_count == embedded.vector_count
    with indexing.engine.connect() as connection:
        edges = connection.scalar(
            text("SELECT count(*) FROM lineage_edges WHERE child_type = 'vector_collection'")
        )
    assert edges == 1


def test_index_rejects_mismatched_collections_and_retries_unavailable_qdrant(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
) -> None:
    source = chunk_set(ingestion, normalization, chunking, "mismatch.txt", PROSE)
    embedded = embedding.embed(source)
    assert embedded.embedding_set_id is not None
    name = indexing.collection(embedded.model, embedded.model_id)
    indexing.client.create_collection(
        name, vectors_config=models.VectorParams(size=8, distance=models.Distance.COSINE)
    )
    with pytest.raises(ArtifactIntegrityError, match="does not have 384 cosine vectors"):
        indexing.index(embedded.embedding_set_id)

    delays: list[float] = []
    unavailable = IndexingService(
        indexing.engine,
        QdrantClient(url="http://127.0.0.1:9", timeout=1, check_compatibility=False),
        indexing.settings.model_copy(update={"retry_backoff_seconds": 0.25}),
        sleep=delays.append,
    )
    with pytest.raises(ResponseHandlingException):
        unavailable.index(embedded.embedding_set_id)
    assert delays == [0.25, 0.5]
    with indexing.engine.connect() as connection:
        statuses = connection.execute(
            text(
                "SELECT a.status, a.error_type FROM stage_attempts a WHERE a.stage = 'indexing' "
                "ORDER BY a.started_at"
            )
        ).all()
    assert [tuple(row) for row in statuses][-3:] == [("failed", "ResponseHandlingException")] * 3
