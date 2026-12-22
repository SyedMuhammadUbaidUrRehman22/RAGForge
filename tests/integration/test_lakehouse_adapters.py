"""The lakehouse as operators use it: the CLI and the Dagster jobs, end to end."""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import orjson
import pytest
from sqlalchemy import text

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from lakehouse_support import build_document
from typer.testing import CliRunner

from ragforge.cli import app
from ragforge.evaluation.retrieval import RetrievalEvaluator, load_dataset
from ragforge.lakehouse.store import Lakehouse
from ragforge.lakehouse.tables import TABLES
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.garbage import GarbageCollector

pytestmark = pytest.mark.integration

QUESTION = '{"id": "q", "question": "What does a snapshot isolate?", "documents": ["a.md"]}\n'
BM25 = RetrievalRequest(query="-", method="bm25")


@pytest.fixture
def deployed(lakehouse: Lakehouse, tmp_path: Path) -> Iterator[Lakehouse]:
    """The CLI, using this test's schema, bucket, and DuckDB file."""

    lakehouse.settings = lakehouse.settings.model_copy(
        update={
            "lakehouse_duckdb_path": tmp_path / "analytics" / "lakehouse.duckdb",
            "evaluation_dataset": tmp_path / "questions.jsonl",
            "evaluation_root": tmp_path,
            "lakehouse_max_attempts": 1,
        }
    )
    with (
        patch("ragforge.cli.get_settings", return_value=lakehouse.settings),
        patch.object(Lakehouse, "from_settings", return_value=lakehouse),
        patch.object(lakehouse.engine, "dispose"),
    ):
        yield lakehouse


def run(*arguments: str, exit_code: int = 0) -> Any:
    """The JSON on the last line of standard output, after the log lines."""

    result = CliRunner().invoke(app, ["lakehouse", *arguments])
    assert result.exit_code == exit_code, result.output
    if exit_code:
        assert "error: " in result.stderr, result.output
        return result.stderr
    return orjson.loads(result.stdout.splitlines()[-1])


def test_an_old_evaluation_is_explained_from_the_command_line(
    deployed: Lakehouse, ingestion: Any, retrieval: RetrievalService, tmp_path: Path
) -> None:
    assert "lakehouse sync" in run("query", "SELECT 1", exit_code=2)
    assert run("status")["head"] is None

    build_document(ingestion, tmp_path / "a.md", "# A\n\nA snapshot isolates its readers.")
    build_document(ingestion, tmp_path / "b.md", "# B\n\nThis document will be deleted.")
    (tmp_path / "questions.jsonl").write_text(QUESTION, encoding="utf-8")
    dataset = load_dataset(tmp_path / "questions.jsonl", tmp_path)
    [report] = RetrievalEvaluator(retrieval).evaluate(dataset, [BM25], k=5)
    evaluation = str(report.evaluation_run_id)

    synced = run("sync")
    assert (synced["outcome"], synced["complete"]) == ("created", True)
    assert [pin["status"] for pin in synced["pins"]] == ["pinned"]
    again = run("sync")
    assert (again["outcome"], again["commits"], again["pins"]) == ("unchanged", [], [])

    # The corpus changes, and PostgreSQL forgets the old indexes.
    build_document(ingestion, tmp_path / "a.md", "# A\n\nEntirely different words.")
    with deployed.engine.connect() as connection:
        doomed = connection.scalar(
            text("SELECT document_id FROM documents WHERE source_uri LIKE '%b.md'")
        )
    ingestion.delete_document(doomed)
    collector = GarbageCollector(deployed.engine, retention_seconds=0)
    collected = [
        collector.collect_lexical_index_set(found.chunk_set_id, found.analyzer)
        for found in collector.inactive_lexical_index_sets()
    ]
    assert collected == [True, True]
    assert run("sync")["outcome"] == "created"

    query = "SELECT count(*) AS n FROM documents WHERE lifecycle_state = 'active'"
    assert run("query", query) == {"n": 1}
    assert run("query", query, "--evaluation", evaluation) == {"n": 2}
    assert run("query", query, "--commit", str(synced["commits"][-1])) == {"n": 2}
    output = tmp_path / "corpus.jsonl"
    found = run("corpus", evaluation, "--output", str(output))
    assert found["corpus_sha256"] == report.corpus_sha256
    texts = [orjson.loads(line)["text"] for line in output.read_bytes().splitlines()]
    assert len(texts) == found["chunks"] == 2
    assert any("isolates its readers" in chunk for chunk in texts)

    with deployed.exclusive():
        assert "another lakehouse command is running" in run("sync", exit_code=1)
    status = run("status")
    assert set(status["pending_records"].values()) == {0}
    assert (status["tables_to_evolve"], status["rows_to_backfill"]) == ([], {})
    assert run("evolve")["outcome"] == run("backfill")["outcome"] == "unchanged"
    assert run("commits", "--limit", "1")["commit_id"] == status["head"]["commit_id"]
    assert run("maintain", "--dry-run")["dry_run"] is True
    validated = run("validate")
    assert validated["failures"] == [] and validated["commit_id"] == status["head"]["commit_id"]

    assert run("release", evaluation, "--note", "report published")["status"] == "released"
    assert run("pins")["status"] == "released"
    for refused in (
        ("release", evaluation, "--note", "twice"),
        ("corpus", evaluation),
        ("query", "DROP TABLE documents"),
        ("query", "SELECT * FROM nothing"),
        ("query", "SELECT 1", "--commit", "1", "--as-of", "2026-01-01"),
        ("query", "SELECT 1", "--commit", "999999"),
        ("backfill", "--table", "documents"),
    ):
        run(*refused, exit_code=2)


def test_old_deployments_evolve_and_backfill_from_the_command_line(
    deployed: Lakehouse, ingestion: Any, tmp_path: Path
) -> None:
    current = deployed.definitions
    deployed.definitions = {table.name: table.at_version(1) for table in TABLES}
    build_document(ingestion, tmp_path / "a.md", "# A\n\nThree more words.")
    assert run("sync")["complete"] is True

    deployed.definitions = current
    build_document(ingestion, tmp_path / "b.md", "# B\n\nWritten by the new code.")
    assert run("status")["tables_to_evolve"] == ["normalized_documents"]
    assert "ragforge lakehouse evolve" in run("sync", exit_code=2)
    assert run("evolve")["outcome"] == "created"
    assert run("sync")["complete"] is True
    query = "SELECT count(*) AS n, count(word_count) AS counted FROM normalized_documents"
    assert run("query", query) == {"n": 2, "counted": 1}
    assert run("status")["rows_to_backfill"] == {"normalized_documents": 1}
    assert run("backfill", "--table", "normalized_documents")["remaining"] == {}
    assert run("query", query) == {"n": 2, "counted": 2}


def test_dagster_exports_and_pins_right_after_an_evaluation(
    deployed: Lakehouse, ingestion: Any, retrieval: RetrievalService, tmp_path: Path
) -> None:
    pytest.importorskip("dagster")
    from ragforge.orchestration import definitions

    build_document(ingestion, tmp_path / "a.md", "# A\n\nA snapshot isolates its readers.")
    (tmp_path / "questions.jsonl").write_text(QUESTION, encoding="utf-8")
    services: Any = SimpleNamespace(
        engine=deployed.engine,
        ingestion=ingestion,
        indexing=SimpleNamespace(client=retrieval.client),
    )
    platform = object.__new__(definitions.Platform)
    platform.services, platform.settings, platform.model = services, deployed.settings, None
    platform.__dict__["lakehouse"] = deployed
    platform.__dict__["retrieval"] = retrieval
    defs = definitions.build_definitions(
        deployed.settings, resources={definitions.RESOURCE: platform}
    )

    with patch.object(definitions, "STANDARD_CONFIGURATIONS", (BM25,)):
        done = defs.resolve_job_def("retrieval_evaluation_job").execute_in_process()
    assert done.success
    [exported] = done.asset_materializations_for_node("lakehouse_export")
    assert exported.metadata["evaluations_pinned"].value == 1
    assert exported.metadata["exported/evaluation_results"].value == 1

    assert defs.resolve_job_def("lakehouse_export_job").execute_in_process().success
    assert defs.resolve_job_def("lakehouse_validation_job").execute_in_process().success
    assert defs.resolve_job_def("lakehouse_maintenance_job").execute_in_process().success
    with deployed.engine.connect() as connection:
        runs = connection.execute(
            text(
                "SELECT stage, status, count(DISTINCT correlation_id) FROM pipeline_runs "
                "WHERE stage LIKE 'lakehouse%' GROUP BY 1, 2 ORDER BY 1"
            )
        ).all()
    assert [tuple(row) for row in runs] == [
        ("lakehouse_maintenance", "succeeded", 1),
        ("lakehouse_sync", "succeeded", 2),
        ("lakehouse_validation", "succeeded", 1),
    ]
