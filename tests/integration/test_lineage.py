"""M10 acceptance: any retrieval hit leads back to its original bytes, and that is provable."""

from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import orjson
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from typer.testing import CliRunner

from ragforge.api.app import create_app
from ragforge.cli import app
from ragforge.domain.errors import NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.lineage import Lineage, LineageService
from ragforge.orchestration.pipeline import Services
from ragforge.orchestration.reconciliation import Reconciler
from ragforge.orchestration.sequential import build_files
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalResult, RetrievalService
from ragforge.storage.objects import split_uri

pytestmark = pytest.mark.integration

FIXTURES = Path(__file__).parents[1] / "fixtures" / "parsing"


@pytest.fixture
def services(
    ingestion: IngestionService,
    normalization: NormalizationService,
    chunking: ChunkingService,
    embedding: EmbeddingService,
    indexing: IndexingService,
    lexical: LexicalIndexService,
) -> Services:
    return Services(ingestion, normalization, chunking, embedding, indexing, lexical)


@pytest.fixture
def tracer(services: Services) -> LineageService:
    return LineageService(services)


@pytest.fixture
def note(tmp_path: Path, services: Services) -> Path:
    path = tmp_path / "note.md"
    path.write_bytes(b"# Backoff\n\nFailures are retried with exponential backoff.\n")
    build_files(services, [path])
    return path


def ask(retrieval: RetrievalService, query: str, method: str = "hybrid") -> RetrievalResult:
    return retrieval.retrieve(RetrievalRequest(query=query, method=method))  # type: ignore[arg-type]


def outcome(lineage: Lineage) -> dict[str, bool | None]:
    assert lineage.checks is not None
    return {check.step.partition(":")[0]: check.ok for check in lineage.checks}


INTACT = dict.fromkeys(("bronze", "silver", "parsing", "chunking", "edges", "embedding"), True)


@pytest.mark.parametrize(
    ("name", "query", "parser", "span"),
    [
        ("report.pdf", "report", "pdf@1", "page"),
        ("article.html", "article", "html@1", None),
        ("article.md", "article", "markdown@1", None),
        ("legacy-cp1252.txt", "the", "text@1", None),
    ],
)
def test_a_hit_of_every_format_is_traced_and_proven(
    services: Services,
    retrieval: RetrievalService,
    tracer: LineageService,
    name: str,
    query: str,
    parser: str,
    span: str | None,
) -> None:
    path = FIXTURES / name
    build_files(services, [path])
    result = ask(retrieval, query, "vector")
    assert result.retrieval_run_id is not None
    for hit in result.hits:
        lineage = tracer.trace_hit(result.retrieval_run_id, hit.rank, verify=True)
        assert outcome(lineage) == INTACT, lineage.checks
        assert lineage.verified
        # Every transformation is named with its version, down to the original file.
        assert lineage.retrieval is not None and lineage.retrieval.fingerprint == result.fingerprint
        assert lineage.retrieval.configuration["model"] == "hashing@1"
        [embedding] = lineage.embeddings
        assert (embedding.model, embedding.model_name) == ("hashing@1", "feature-hashing")
        assert (lineage.chunk.chunk_id, lineage.chunk.text) == (hit.chunk_id, hit.text)
        assert lineage.chunk.chunker_version == "recursive@1"
        assert lineage.silver.parser_version == parser
        assert lineage.source.source_uri == path.resolve().as_uri() or (
            lineage.source.source_uri.casefold() == path.resolve().as_uri().casefold()
        )
        bucket, key = split_uri(lineage.bronze.storage_uri)
        assert services.ingestion.objects.get_object(bucket, key).read() == path.read_bytes()
        assert [(e.parent_type, e.child_type) for e in lineage.edges] == [
            ("document_version", "normalized_document"),
            ("normalized_document", "chunk_set"),
            ("chunk_set", "embedding_set"),
            ("embedding_set", "vector_collection"),
        ]
        assert {s.kind for s in lineage.source_spans or []} == ({span} if span else set())
        runs = {embedding.run_id, lineage.chunk.run_id, lineage.silver.run_id}
        with services.engine.connect() as connection:
            stages = connection.scalars(
                text("SELECT stage FROM pipeline_runs WHERE run_id = ANY(:runs)"),
                {"runs": list(runs)},
            )
            assert set(stages) == {"embedding", "chunking", "normalization"}


def test_a_hit_stays_traceable_after_its_document_changed_and_was_collected(
    note: Path, services: Services, retrieval: RetrievalService, tracer: LineageService
) -> None:
    original = note.read_bytes()
    result = ask(retrieval, "exponential backoff", "vector")
    assert result.retrieval_run_id is not None
    note.write_bytes(b"# Backoff\n\nFailures are final now.\n")
    build_files(services, [note])
    Reconciler(services, services.indexing.settings).reconcile(
        repair=True, garbage_retention_seconds=0
    )
    lineage = tracer.trace_hit(result.retrieval_run_id, verify=True)
    assert not lineage.source.is_current_version
    assert lineage.chunk.text == result.hits[0].text
    # The embedding set is gone, and that is said instead of being called an error.
    assert outcome(lineage) == {**INTACT, "embedding": None} and lineage.verified
    [embedding] = lineage.embeddings
    assert embedding.embedding_set_id is None and embedding.model == "hashing@1"
    assert len(lineage.edges) == 2
    bucket, key = split_uri(lineage.bronze.storage_uri)
    assert services.ingestion.objects.get_object(bucket, key).read() == original

    services.ingestion.delete_document(result.hits[0].document_id)
    assert tracer.trace_hit(result.retrieval_run_id).source.lifecycle_state == "deleted"


def test_each_step_is_really_checked(
    note: Path, services: Services, retrieval: RetrievalService, tracer: LineageService
) -> None:
    result = ask(retrieval, "exponential backoff")
    run = result.retrieval_run_id
    assert run is not None
    intact = tracer.trace_hit(run, verify=True)
    assert outcome(intact) == INTACT
    objects = services.ingestion.objects

    def execute(sql: str, **parameters: Any) -> None:
        with services.engine.begin() as connection:
            assert connection.execute(text(sql), parameters).rowcount == 1

    def failing() -> set[str]:
        lineage = tracer.trace_hit(run, verify=True)
        assert not lineage.verified
        return {step for step, ok in outcome(lineage).items() if ok is False}

    for uri, expected in (
        (intact.bronze.storage_uri, {"bronze", "parsing"}),
        (intact.silver.storage_uri, {"silver"}),
    ):
        bucket, key = split_uri(uri)
        kept = objects.get_object(bucket, key).read()
        objects.put_object(bucket, key, BytesIO(b"x" * len(kept)), len(kept))
        assert failing() == expected
        objects.put_object(bucket, key, BytesIO(kept), len(kept))

    chunk = {"id": intact.chunk.chunk_id}
    shift = (
        "UPDATE chunks SET start_offset = start_offset {0} 1, end_offset = end_offset {0} 1 "
        "WHERE chunk_id = :id"
    )
    execute(shift.format("+"), **chunk)
    assert failing() == {"chunking"}
    execute(shift.format("-"), **chunk)

    [embedding] = intact.embeddings
    services.indexing.client.set_payload(
        embedding.collection, {"text_sha256": "0" * 64}, points=[str(intact.chunk.chunk_id)]
    )
    assert failing() == {"embedding"}
    services.indexing.index(embedding.embedding_set_id, force=True)  # type: ignore[arg-type]

    execute(
        "UPDATE embedding_vectors SET vector = set_byte(vector, 0, get_byte(vector, 0) # 1) "
        "WHERE text_sha256 = :sha",
        sha=intact.chunk.text_sha256,
    )
    assert failing() == {"embedding"}
    execute(
        "UPDATE embedding_vectors SET vector = set_byte(vector, 0, get_byte(vector, 0) # 1) "
        "WHERE text_sha256 = :sha",
        sha=intact.chunk.text_sha256,
    )

    execute("DELETE FROM lineage_edges WHERE parent_type = 'normalized_document'")
    assert failing() == {"edges"}


def test_bm25_hits_name_no_model_and_chunks_list_every_model(
    note: Path, services: Services, retrieval: RetrievalService, tracer: LineageService
) -> None:
    result = ask(retrieval, "exponential", "bm25")
    assert result.retrieval_run_id is not None
    lexical = tracer.trace_hit(result.retrieval_run_id, verify=True)
    assert lexical.embeddings == [] and lexical.verified
    assert lexical.retrieval is not None
    assert lexical.retrieval.configuration["analyzer"] == "terms@1"

    embedded = services.embedding.embed(lexical.chunk.chunk_set_id, "subword-hashing")
    assert embedded.embedding_set_id is not None
    services.indexing.index(embedded.embedding_set_id)
    every = tracer.trace_chunk(lexical.chunk.chunk_id, verify=True)
    assert [e.model for e in every.embeddings] == ["hashing@1", "subword-hashing@1"]
    assert every.retrieval is None and every.verified and len(every.edges) == 6


def test_adapters_and_unknown_records(
    note: Path, services: Services, retrieval: RetrievalService, tracer: LineageService
) -> None:
    result = ask(retrieval, "exponential backoff")
    run, chunk = result.retrieval_run_id, result.hits[0].chunk_id
    assert run is not None
    for missing in (lambda: tracer.trace_hit(uuid4()), lambda: tracer.trace_chunk(uuid4())):
        with pytest.raises(NotFoundError):
            missing()
    with pytest.raises(NotFoundError, match="Hit 99 of this retrieval run not found"):
        tracer.trace_hit(run, 99)

    api = create_app(
        services.ingestion,
        services.normalization,
        services.chunking,
        services.embedding,
        services.indexing,
        services.lexical,
        retrieval,
    )
    with TestClient(api) as client:
        plain = client.get(f"/retrieval-runs/{run}/hits/1/lineage").json()
        assert plain["checks"] is None and plain["chunk"]["chunk_id"] == str(chunk)
        proven = client.get(f"/chunks/{chunk}/lineage", params={"verify": True}).json()
        assert all(check["ok"] for check in proven["checks"])
        assert client.get(f"/retrieval-runs/{run}/hits/99/lineage").status_code == 404
        assert client.get(f"/retrieval-runs/{run}/hits/0/lineage").status_code == 422
        assert client.get(f"/chunks/{uuid4()}/lineage").status_code == 404

    runner = CliRunner()

    def cli(*arguments: UUID | str) -> Any:
        with (
            patch("ragforge.cli.get_settings", return_value=services.indexing.settings),
            patch.object(Services, "from_settings", return_value=services),
            patch.object(Services, "close"),
        ):
            return runner.invoke(app, ["lineage", *map(str, arguments)])

    shown = cli(run, "--rank", "1", "--verify")
    assert shown.exit_code == 0, shown.output
    assert orjson.loads(shown.output.splitlines()[-1])["bronze"]["mime_type"] == "text/markdown"
    assert cli(chunk, "--chunk").exit_code == 0
    assert cli(uuid4()).exit_code == 2
    with services.engine.begin() as connection:
        connection.execute(
            text("UPDATE chunks SET start_offset = start_offset + 1, end_offset = end_offset + 1")
        )
    assert cli(run, "--verify").exit_code == 1
