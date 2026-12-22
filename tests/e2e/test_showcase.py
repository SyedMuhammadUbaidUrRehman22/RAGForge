"""The scripted demonstration end to end, as `ragforge demo run` runs it.

One run covers the whole story on real services and processes: ingest, change, migrate,
promote, roll back, trace, kill a worker, exhaust retries, replay, and reconcile. Every claim
is checked by the showcase itself; this test checks the showcase's verdict and its report.
"""

import os
from pathlib import Path

import orjson
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text
from typer.testing import CliRunner

from ragforge.cli import app
from ragforge.config import get_settings
from ragforge.demo.sandbox import broker_reachable

pytestmark = pytest.mark.integration

DOCUMENTS = 50
VARIABLES = {
    "RAGFORGE_DATABASE_URL": "RAGFORGE_TEST_DATABASE_URL",
    "RAGFORGE_MINIO_ENDPOINT": "RAGFORGE_TEST_MINIO_ENDPOINT",
    "RAGFORGE_QDRANT_URL": "RAGFORGE_TEST_QDRANT_URL",
    "RAGFORGE_KAFKA_BOOTSTRAP_SERVERS": "RAGFORGE_TEST_KAFKA_BOOTSTRAP",
}


@pytest.fixture(autouse=True)
def servers(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, source in VARIABLES.items():
        if not (value := os.getenv(source)):
            pytest.skip(f"set {source} to run the showcase")
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    if not broker_reachable(get_settings()):
        pytest.fail("the broker named by RAGFORGE_TEST_KAFKA_BOOTSTRAP does not answer")


def test_the_showcase_proves_every_claim(tmp_path: Path) -> None:
    output = tmp_path / "report"
    arguments = ["--documents", str(DOCUMENTS), "--queries", "20", "--output", str(output)]
    try:
        result = CliRunner().invoke(app, ["demo", "run", *arguments])
    finally:
        settings = get_settings()
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output[-4000:]
    report = orjson.loads((output / "showcase.json").read_bytes())
    assert [check["claim"] for check in report["checks"] if not check["ok"]] == []
    assert len(report["checks"]) == 18

    assert (report["change"]["changed"], report["change"]["unchanged"]) == (4, 46)
    assert report["change"]["stages_skipped"] == 46 * 5
    migration, recovery = report["migration"], report["recovery"]
    assert migration["incumbent_digest_before"] == migration["incumbent_digest_after"]
    assert migration["report"]["passed"] and migration["second_migration_vectors_generated"] == 0
    assert all(check["ok"] for check in migration["example"]["checks"])
    assert (recovery["dead_letters"], recovery["replayed"], recovery["retries"]) == (4, 4, 8)
    assert report["reconciliation"]["left"] == 0

    shown = (output / "showcase.md").read_text("utf-8")
    assert "Every check passed" in shown and "FAIL" not in shown
    for part in ("Unchanged work", "Throughput", "Retrieval quality", "recovery", "Lineage"):
        assert part in shown
    assert str(tmp_path) not in shown  # a report can be shared without naming the machine
    logs = {path.stem: path.read_text("utf-8") for path in (output / "logs").glob("*.log")}
    assert "the model does not answer" in logs["embedding-1-killed"]
    assert "event_dead_lettered" in logs["embedding-2-refused"]
    assert "event_handled" in logs["embedding-3-healthy"]

    # The sandbox is gone from every store.
    engine = create_engine(settings.database_url)
    with engine.connect() as connection:
        schemas = connection.scalars(text("SELECT nspname FROM pg_namespace")).all()
    engine.dispose()
    client = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    collections = [collection.name for collection in client.get_collections().collections]
    client.close()
    assert not [name for name in (*schemas, *collections) if name.startswith("demo_")]


def test_the_showcase_refuses_to_overwrite_a_report(tmp_path: Path) -> None:
    (tmp_path / "showcase.md").write_text("mine")
    result = CliRunner().invoke(app, ["demo", "run", "--output", str(tmp_path)])
    assert result.exit_code == 2 and "is not empty" in result.output
    assert (tmp_path / "showcase.md").read_text() == "mine"
