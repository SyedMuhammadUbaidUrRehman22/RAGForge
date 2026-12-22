"""DuckDB and dbt over a real exported corpus: what passes, what fails, and what is left behind."""

import logging
import math
import os
import shutil
import subprocess
import sys
import warnings
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy import Engine, text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")
pytest.importorskip("dbt.adapters.duckdb", reason="needs the lakehouse extra")

import duckdb
import structlog
import yaml
from conftest import record_run
from lakehouse_support import build_document, export_all
from pyiceberg.types import StringType

from ragforge.domain.errors import ConflictError
from ragforge.embeddings.service import EmbeddingService
from ragforge.evaluation.retrieval import RetrievalEvaluator, load_dataset
from ragforge.ingestion.service import IngestionService
from ragforge.lakehouse.errors import LakehouseUnavailableError
from ragforge.lakehouse.store import Lakehouse
from ragforge.lakehouse.tables import TABLES, Column, Evolution
from ragforge.lakehouse.validation import (
    PROJECT,
    LakehouseChecksFailedError,
    LakehouseValidator,
    run_dbt,
)
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.service import RetrievalRequest, RetrievalService

pytestmark = pytest.mark.integration

SIZE, OVERLAP = 24, 8
# Code points outside the Basic Multilingual Plane, a joined emoji, and combining marks that
# have no precomposed form, so normalization keeps them as separate code points.
TRICKY = "\U0001f680 \U0001f469\u200d\U0001f469\u200d\U0001f467 x\u0302 q\u0323\u0307 \U0001d538"


def article(topic: str, paragraphs: int) -> str:
    # Several short sentences a paragraph, so that the chunker has something to overlap.
    body = "\n\n".join(
        f"Paragraph {number} about {topic} {TRICKY}. It keeps\u00a0words. So it is. We see."
        for number in range(paragraphs)
    )
    return f"# {topic.title()}\n\n{body}\n"


def ingest_chunked(ingestion: IngestionService, path: Path, content: str) -> tuple[UUID, UUID, str]:
    """Ingest a CRLF file, normalize it, chunk it small with overlap, and index it."""

    engine, objects, settings = ingestion.engine, ingestion.objects, ingestion.settings
    path.write_bytes(content.replace("\n", "\r\n").encode())
    document = ingestion.ingest_file(path).document_id
    normalized = NormalizationService(engine, objects, settings).normalize(document)
    assert normalized.normalization_id is not None
    chunked = ChunkingService(engine, objects, settings).chunk(
        normalized.normalization_id, chunk_size=SIZE, overlap=OVERLAP
    )
    assert chunked.chunk_set_id is not None
    LexicalIndexService(engine, settings).index(chunked.chunk_set_id)
    return document, chunked.chunk_set_id, chunked.fingerprint


def rows(engine: Engine, sql: str, **parameters: Any) -> list[Any]:
    with engine.connect() as connection:
        return list(connection.execute(text(sql), parameters).all())


def query(database: Path, sql: str) -> list[dict[str, Any]]:
    with duckdb.connect(str(database), read_only=True) as connection:
        cursor = connection.execute(sql)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def files(directory: Path) -> set[str]:
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if "__pycache__" not in path.parts
    }


@pytest.fixture
def corpus(
    tmp_path: Path,
    ingestion: IngestionService,
    embedding: EmbeddingService,
    retrieval: RetrievalService,
) -> dict[str, UUID]:
    """Two versions of an embedded guide, an unembedded note, a deleted and a raw document,
    and two recorded BM25 evaluations with a corpus change between them."""

    documents = tmp_path / "documents"
    documents.mkdir()
    _, first_set, _ = ingest_chunked(ingestion, documents / "guide.md", article("snapshots", 8))
    guide, second_set, fingerprint = ingest_chunked(
        ingestion, documents / "guide.md", article("snapshot isolation", 10)
    )
    for chunk_set in (first_set, second_set):
        embedding.embed(chunk_set)
    note, _, _ = ingest_chunked(ingestion, documents / "note.md", article("compaction", 4))
    gone, _, _ = ingest_chunked(ingestion, documents / "gone.md", article("vacuum", 3))
    ingestion.delete_document(gone)
    (documents / "raw.md").write_text("# Raw\n\nNot normalized yet.", encoding="utf-8")
    raw = ingestion.ingest_file(documents / "raw.md").document_id

    dataset = tmp_path / "questions.jsonl"
    dataset.write_text(
        '{"id": "q1", "question": "snapshot isolation paragraph", "documents": ["guide.md"]}\n'
        '{"id": "q2", "question": "compaction words", "documents": ["note.md"]}\n',
        encoding="utf-8",
    )
    loaded = load_dataset(dataset, documents)
    request = RetrievalRequest(query="-", method="bm25", chunking_fingerprint=fingerprint)
    evaluator = RetrievalEvaluator(retrieval)
    evaluator.evaluate(loaded, [request], k=5)
    ingest_chunked(ingestion, documents / "noise.md", article("snapshot isolation compaction", 6))
    evaluator.evaluate(loaded, [request], k=5)
    return {"guide": guide, "note": note, "raw": raw}


def test_a_real_corpus_passes_every_check_and_each_broken_thing_fails_its_own_check(
    lakehouse: Lakehouse,
    corpus: dict[str, UUID],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    commit = export_all(lakehouse)
    home, cwd = tmp_path / "home", tmp_path / "cwd"
    home.mkdir()
    cwd.mkdir()
    (cwd / ".env").write_text(
        "RAGFORGE_TEST_MARKER=loaded-by-dbt\nDBT_RESOURCE_TYPES=model\n", encoding="utf-8"
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("DBT_RESOURCE_TYPES", "model")  # would skip every check
    monkeypatch.chdir(cwd)
    target = Path("out") / "analytics.duckdb"

    def process_state() -> tuple[Any, ...]:
        root = logging.getLogger()
        return (
            # Hashes, so that a failure does not print the values.
            {name: hash(value) for name, value in os.environ.items()},
            list(warnings.filters),
            list(root.handlers),
            root.level,
            sys.stdout,
            sys.stderr,
        )

    package = files(PROJECT)
    capfd.readouterr()
    with monkeypatch.context() as patched, structlog.testing.capture_logs() as logs:
        # pytest's handlers would keep a library's `logging.basicConfig()` from showing.
        patched.setattr(logging.root, "handlers", [])
        before = process_state()
        report = LakehouseValidator(lakehouse).validate(path=target)
        assert process_state() == before

    assert report.failures == []
    assert (report.commit_id, report.models) == (commit.commit_id, 5)
    assert report.checks > 100 and report.duckdb_path == str(cwd / target)
    assert capfd.readouterr().out == ""
    assert "lakehouse_validation_finished" in [entry["event"] for entry in logs]
    assert files(PROJECT) == package
    assert files(home) == set()
    assert files(cwd) == {".env", "out", "out/analytics.duckdb"}
    [attempt] = rows(
        lakehouse.engine,
        "SELECT a.outcome, a.byte_count, r.status FROM pipeline_runs r "
        "JOIN stage_attempts a ON a.run_id = r.run_id WHERE r.run_id = :run",
        run=report.run_id,
    )
    assert tuple(attempt) == ("created", (cwd / target).stat().st_size, "succeeded")

    assert_models_agree_with_postgresql(cwd / target, lakehouse.engine, corpus)
    assert_each_breakage_is_caught(cwd / target, tmp_path / "broken", lakehouse.engine, corpus)


def assert_models_agree_with_postgresql(
    database: Path, engine: Engine, corpus: dict[str, UUID]
) -> None:
    documented = yaml.safe_load((PROJECT / "models/models.yml").read_text(encoding="utf-8"))
    for model in documented["models"]:
        columns = list(query(database, f"SELECT * FROM {model['name']} LIMIT 1")[0])
        assert columns == [column["name"] for column in model["columns"]], model["name"]

    found = {row["document_id"]: row for row in query(database, "SELECT * FROM corpus_documents")}
    active = rows(engine, "SELECT document_id FROM documents WHERE lifecycle_state = 'active'")
    assert set(found) == {str(row.document_id) for row in active} and len(found) == 4
    guide = found[str(corpus["guide"])]
    [current] = rows(
        engine,
        "SELECT n.char_count, n.title, (SELECT count(*) FROM chunk_sets s "
        "WHERE s.version_id = d.current_version_id) AS sets FROM documents d "
        "JOIN normalized_documents n ON n.version_id = d.current_version_id "
        "WHERE d.document_id = :id",
        id=corpus["guide"],
    )
    assert (guide["characters"], guide["title"], guide["chunk_sets"]) == tuple(current)
    assert guide["words"] == len(article("snapshot isolation", 10).replace("# ", "").split())
    assert guide["has_lexical_index"] and guide["has_embeddings"]
    assert not found[str(corpus["note"])]["has_embeddings"]
    unread = found[str(corpus["raw"])]
    assert (unread["chunk_sets"], unread["characters"], unread["has_lexical_index"]) == (
        0,
        None,
        False,
    )

    chunks = rows(
        engine,
        "SELECT chunk_set_id, token_count, start_offset, end_offset FROM chunks "
        "ORDER BY chunk_set_id, chunk_index",
    )
    tokens = [chunk.token_count for chunk in chunks]
    covered: set[tuple[UUID, int]] = set()
    for chunk in chunks:
        covered.update(
            (chunk.chunk_set_id, position)
            for position in range(chunk.start_offset, chunk.end_offset)
        )
    characters = sum(chunk.end_offset - chunk.start_offset for chunk in chunks)
    [profile] = query(database, "SELECT * FROM chunking_profile")
    assert profile["chunk_sets"] == len({chunk.chunk_set_id for chunk in chunks})
    assert (profile["chunks"], profile["tokens"]) == (len(tokens), sum(tokens))
    assert (profile["min_tokens"], profile["median_tokens"], profile["max_tokens"]) == (
        min(tokens),
        median(tokens),
        max(tokens),
    )
    assert profile["overlap_share"] == pytest.approx(1 - len(covered) / characters, abs=1e-6)
    assert profile["overlap_share"] > 0

    [coverage] = query(database, "SELECT * FROM embedding_coverage")
    [totals] = rows(
        engine,
        "SELECT count(*) AS sets, sum(s.chunk_count) AS chunks, "
        "count(e.embedding_set_id) AS covered_sets, "
        "sum(s.chunk_count) FILTER (WHERE e.embedding_set_id IS NOT NULL) AS covered "
        "FROM chunk_sets s JOIN documents d ON d.current_version_id = s.version_id "
        "LEFT JOIN embedding_sets e ON e.chunk_set_id = s.chunk_set_id "
        "WHERE d.lifecycle_state = 'active'",
    )
    assert (coverage["chunk_sets"], coverage["chunks"]) == (totals.sets, totals.chunks)
    assert (coverage["covered_chunk_sets"], coverage["covered_chunks"]) == (1, totals.covered)
    assert coverage["model"] == "hashing@1"
    assert coverage["covered_share"] == pytest.approx(totals.covered / totals.chunks, abs=1e-6)

    stages = query(
        database,
        "SELECT stage, sum(runs) AS runs, sum(attempts) AS attempts, sum(bytes) AS bytes "
        "FROM stage_daily GROUP BY stage",
    )
    expected = rows(
        engine,
        "SELECT a.stage, count(DISTINCT a.run_id) AS runs, count(*) AS attempts, "
        "COALESCE(sum(a.byte_count), 0) AS bytes FROM stage_attempts a "
        "WHERE a.stage NOT LIKE 'lakehouse%' GROUP BY a.stage",
    )
    assert {row["stage"]: (row["runs"], row["attempts"], row["bytes"]) for row in stages} == {
        row.stage: (row.runs, row.attempts, row.bytes) for row in expected
    }

    quality = query(database, "SELECT * FROM retrieval_quality ORDER BY evaluated_at")
    recorded = rows(engine, "SELECT metrics FROM evaluation_runs ORDER BY created_at")
    for found_run, row in zip(quality, recorded, strict=True):
        for metric in ("recall", "precision", "mrr", "ndcg", "document_recall", "document_mrr"):
            assert math.isclose(found_run[metric], row.metrics[metric], abs_tol=1e-6), metric
    first, second = quality
    assert first["previous_evaluation_run_id"] is None and first["ndcg_change"] is None
    assert second["previous_evaluation_run_id"] == first["evaluation_run_id"]
    for metric in ("ndcg", "recall"):
        change = recorded[1].metrics[metric] - recorded[0].metrics[metric]
        assert second[f"{metric}_change"] == pytest.approx(change, abs=2e-6), metric


def breakages(chunk_set: str) -> Iterator[tuple[str, list[str], set[str]]]:
    """(what is broken, the statements that break it, the checks that must then fail)."""

    of_set = f"chunk_set_id = '{chunk_set}'"
    chunk = f"{of_set} AND chunk_index = 1"
    row = f"(chunk_set_id, chunk_index) IN (SELECT '{chunk_set}', 1)"
    yield (
        "a shifted offset",
        [
            f"UPDATE raw.chunks SET start_offset = start_offset + 1, end_offset = end_offset + 1 "
            f"WHERE {chunk}"
        ],
        {"chunk_text_is_slice_of_document"},
    )
    yield (
        "a changed chunk text",
        [f"UPDATE raw.chunks SET text = 'X' || substring(text, 2) WHERE {chunk}"],
        {"chunk_text_is_slice_of_document", "chunk_digest_matches_text"},
    )
    yield (
        "a changed document text",
        ["UPDATE raw.normalized_documents SET text = text || ' appended'"],
        {
            "document_digest_matches_text",
            "document_char_count_matches_text",
            "document_word_count_matches_text",
        },
    )
    yield (
        "a missing chunk",
        [f"DELETE FROM raw.chunks WHERE {chunk}"],
        {
            "chunk_numbering_is_contiguous",
            "chunk_set_totals_match_chunks",
            "embeddings_have_their_chunk",
            "embedding_sets_cover_their_chunks",
        },
    )
    yield (
        "a wrong token sum",
        [f"UPDATE raw.corpus_sets SET token_count = token_count + 1 WHERE {of_set}"],
        {"chunk_set_totals_match_chunks"},
    )
    yield (
        "a duplicate key",
        ["INSERT INTO raw.documents SELECT * FROM raw.documents LIMIT 1"],
        {"source_unique_raw_documents_document_id"},
    )
    yield (
        "a duplicate composite key",
        [f"INSERT INTO raw.embeddings SELECT * FROM raw.embeddings WHERE {row}"],
        {"unique_embeddings_key"},
    )
    yield (
        "a missing embedding row",
        [f"DELETE FROM raw.embeddings WHERE {chunk}"],
        {"embedding_sets_cover_their_chunks"},
    )
    yield (
        "a listed model without any row",
        [f"DELETE FROM raw.embeddings WHERE {of_set}"],
        {"listed_embedding_models_have_rows"},
    )
    yield (
        "an impossible attempt number",
        [
            "UPDATE raw.pipeline_facts SET attempt_number = 3 WHERE run_id = "
            "(SELECT min(run_id) FROM raw.pipeline_facts)"
        ],
        {"run_attempts_are_consistent"},
    )
    yield (
        "a metric above one",
        ["UPDATE raw.evaluation_results SET recall = 1.5 WHERE example_id = 'q1'"],
        {"evaluation_metrics_are_shares"},
    )
    yield (
        "unsorted ranks",
        ["UPDATE raw.evaluation_results SET relevant_ranks = [2, 1] WHERE example_id = 'q1'"],
        {"evaluation_ranks_are_ordered"},
    )
    yield (
        "a missing question",
        ["DELETE FROM raw.evaluation_results WHERE example_id = 'q2'"],
        {"evaluation_runs_have_every_question"},
    )
    yield (
        "an unknown state",
        ["UPDATE raw.documents SET lifecycle_state = 'gone' WHERE lifecycle_state = 'deleted'"],
        {"source_accepted_values_raw_documents_lifecycle_state__active__deleted"},
    )
    yield (
        "an active document without a version",
        ["UPDATE raw.documents SET content_sha256 = NULL WHERE lifecycle_state = 'active'"],
        {"active_documents_have_a_current_version"},
    )
    behind = [
        f"DELETE FROM raw.chunks WHERE {of_set}",
        "DELETE FROM raw.normalized_documents WHERE normalization_id IN "
        f"(SELECT normalization_id FROM raw.corpus_sets WHERE {of_set})",
    ]
    yield (
        "a complete commit whose history lags",
        behind,
        {
            "chunk_set_totals_match_chunks",
            "chunk_sets_have_their_silver_artifact",
            "embeddings_have_their_chunk",
            "embedding_sets_cover_their_chunks",
        },
    )
    yield (
        "an incomplete commit whose history lags",
        ["UPDATE raw.lakehouse_commit SET complete = false", *behind],
        set(),
    )


def assert_each_breakage_is_caught(
    database: Path, work: Path, engine: Engine, corpus: dict[str, UUID]
) -> None:
    broken = work / database.name  # the same name, which the compiled SQL refers to
    work.mkdir()
    shutil.copy(database, broken)
    compiled = run_dbt("compile", broken, work)
    assert compiled.success, compiled.exception
    checks = {
        result.node.name: result.node.compiled_code
        for result in compiled.result.results
        if result.node.resource_type == "test"
    }
    [embedded] = rows(
        engine,
        "SELECT e.chunk_set_id FROM embedding_sets e JOIN documents d "
        "ON d.current_version_id = e.version_id WHERE d.document_id = :id",
        id=corpus["guide"],
    )
    with duckdb.connect(str(broken)) as connection:

        def failing() -> set[str]:
            return {
                name
                for name, sql in checks.items()
                if connection.execute(f"SELECT count(*) FROM ({sql}) AS found").fetchone() != (0,)
            }

        assert failing() == set()
        for what, statements, expected in breakages(str(embedded.chunk_set_id)):
            connection.execute("BEGIN")
            for statement in statements:
                connection.execute(statement)
            assert failing() == expected, what
            connection.execute("ROLLBACK")


def test_a_failed_validation_keeps_its_evidence_and_nothing_else_replaces_an_earlier_file(
    lakehouse: Lakehouse,
    ingestion: IngestionService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validator = LakehouseValidator(lakehouse, sleep=lambda _: None)
    target = tmp_path / "out" / "analytics.duckdb"
    with pytest.raises(ConflictError, match="ragforge lakehouse sync"):
        validator.validate(path=target)
    _, chunk_set = build_document(ingestion, tmp_path / "a.md", article("manifests", 3))
    export_all(lakehouse)

    with pytest.raises(ConflictError, match="may not contain a dot"):
        validator.validate(path=tmp_path / "raw.duckdb")
    owner = Column("owner", StringType(), "Added by a later version of the code", required=False)
    later = replace(TABLES[0], evolutions=(Evolution(reason="test", add=(owner,)),))
    ahead = Lakehouse(lakehouse.engine, lakehouse.objects, lakehouse.settings, (later, *TABLES[1:]))
    behind = r"documents is at schema version 1 of 2 \(no column owner\)"
    with pytest.raises(ConflictError, match=behind):
        LakehouseValidator(ahead).validate(path=target)
    assert not target.parent.exists()

    # A load that keeps failing is retried, and leaves the earlier file and nothing else.
    target.parent.mkdir()
    target.write_bytes(b"an earlier good file")
    load = lakehouse.load
    attempts: list[str] = []

    def unavailable(duck: Any, commit: Any, name: str, table: str) -> int:
        if name == "chunks":
            attempts.append(name)
            raise LakehouseUnavailableError("object storage failed for lakehouse table chunks")
        return load(duck, commit, name, table)

    with monkeypatch.context() as patched:
        patched.setattr(lakehouse, "load", unavailable)
        with pytest.raises(LakehouseUnavailableError):
            validator.validate(path=target)
    assert len(attempts) == lakehouse.settings.lakehouse_max_attempts
    assert target.read_bytes() == b"an earlier good file"
    assert files(target.parent) == {target.name}

    with lakehouse.engine.begin() as connection:
        connection.execute(
            text("UPDATE chunk_sets SET token_count = token_count + 1 WHERE chunk_set_id = :id"),
            {"id": chunk_set},
        )
    wrong = export_all(lakehouse)
    with lakehouse.write("sync", record_run(lakehouse.engine)) as session:
        session.commit(complete=False)  # newer, but not what is validated by default
    with (
        structlog.testing.capture_logs() as logs,
        pytest.raises(LakehouseChecksFailedError) as raised,
    ):
        validator.validate(path=target)

    report = raised.value.report
    assert report.commit_id == wrong.commit_id
    [failure] = report.failures
    assert (failure.check, failure.status, failure.failures) == (
        "chunk_set_totals_match_chunks",
        "fail",
        1,
    )
    assert failure.message and failure.message not in str(logs)
    message = (
        f"1 lakehouse checks failed on commit {wrong.commit_id}: chunk_set_totals_match_chunks"
    )
    assert str(raised.value) == message
    [attempt] = rows(
        lakehouse.engine,
        "SELECT r.status, a.outcome, a.error_message, a.attempt_number FROM pipeline_runs r "
        "JOIN stage_attempts a ON a.run_id = r.run_id WHERE r.run_id = :run",
        run=report.run_id,
    )
    assert tuple(attempt) == ("failed", "failed", message, 1)
    [commit] = query(target, "SELECT commit_id FROM raw.lakehouse_commit")
    assert commit == {"commit_id": wrong.commit_id}
    assert files(target.parent) == {target.name}

    if sys.platform != "win32":
        return  # elsewhere an open file can be replaced, and its readers keep the old one
    evidence = target.read_bytes()
    # Only the replacement matters here, so dbt is not run again.
    monkeypatch.setattr("ragforge.lakehouse.validation._build_results", lambda *arguments: [])
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import duckdb, sys; held = duckdb.connect(sys.argv[1], read_only=True); "
            "print('open', flush=True); sys.stdin.read()",
            str(target),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "open"
        with pytest.raises(ConflictError, match="has it open"):
            validator.validate(path=target)
    finally:
        holder.communicate("")
    assert target.read_bytes() == evidence
    assert files(target.parent) == {target.name}
