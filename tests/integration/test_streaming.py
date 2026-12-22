"""M8 acceptance on a real broker: a killed consumer loses and duplicates nothing."""

import asyncio
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, text

from ragforge.config import Settings
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.orchestration.pipeline import DocumentPipeline, Services
from ragforge.processing.chunking.service import ChunkingService
from ragforge.processing.service import NormalizationService
from ragforge.retrieval.lexical import LexicalIndexService

pytestmark = pytest.mark.integration

WORKER = Path(__file__).with_name("event_worker.py")
DEADLINE_SECONDS = 60.0


@pytest.fixture
def settings(indexing: IndexingService) -> Iterator[Settings]:
    bootstrap = os.getenv("RAGFORGE_TEST_KAFKA_BOOTSTRAP")
    if not bootstrap:
        pytest.skip("set RAGFORGE_TEST_KAFKA_BOOTSTRAP to run streaming integration tests")
    admin = pytest.importorskip("aiokafka.admin")
    settings = indexing.settings.model_copy(
        update={
            "events_enabled": True,
            "kafka_bootstrap_servers": bootstrap,
            "events_topic_prefix": "test-" + uuid4().hex[:20],
            "events_partitions": 2,
        }
    )
    yield settings

    async def remove_topics() -> None:
        client = admin.AIOKafkaAdminClient(bootstrap_servers=bootstrap)
        await client.start()
        try:
            prefix = settings.events_topic_prefix + "."
            topics = [name for name in await client.list_topics() if name.startswith(prefix)]
            await client.delete_topics(topics)
        finally:
            await client.close()

    asyncio.run(remove_topics())


@pytest.fixture
def services(
    ingestion: IngestionService, indexing: IndexingService, settings: Settings
) -> Services:
    engine, objects = ingestion.engine, ingestion.objects
    return Services(
        IngestionService(engine, objects, settings),
        NormalizationService(engine, objects, settings),
        ChunkingService(engine, objects, settings),
        EmbeddingService(engine, settings),
        IndexingService(engine, indexing.client, settings),
        LexicalIndexService(engine, settings),
    )


class Processes:
    """Starts RAGForge processes on the test's own schema, buckets, and topics."""

    def __init__(self, engine: Engine, settings: Settings, logs: Path) -> None:
        with engine.connect() as connection:
            schema = connection.scalar(text("SELECT current_schema()"))
        url = os.environ["RAGFORGE_TEST_DATABASE_URL"]
        self.logs = logs
        self.running: list[subprocess.Popen[bytes]] = []
        self.environment = {
            **os.environ,
            "RAGFORGE_DATABASE_URL": f"{url}?options=-csearch_path%3D{schema}",
            "RAGFORGE_MINIO_ENDPOINT": settings.minio_endpoint,
            "RAGFORGE_BRONZE_BUCKET": settings.bronze_bucket,
            "RAGFORGE_SILVER_BUCKET": settings.silver_bucket,
            "RAGFORGE_QDRANT_URL": settings.qdrant_url,
            "RAGFORGE_QDRANT_COLLECTION_PREFIX": settings.qdrant_collection_prefix,
            "RAGFORGE_EVENTS_ENABLED": "true",
            "RAGFORGE_KAFKA_BOOTSTRAP_SERVERS": settings.kafka_bootstrap_servers,
            "RAGFORGE_EVENTS_TOPIC_PREFIX": settings.events_topic_prefix,
            "RAGFORGE_EVENTS_PARTITIONS": str(settings.events_partitions),
        }

    def start(self, name: str, *arguments: str, **environment: str) -> subprocess.Popen[bytes]:
        with (self.logs / f"{name}.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, *arguments],
                env={**self.environment, **environment},
                stdout=log,
                stderr=subprocess.STDOUT,
                # On Windows only a process group of its own can be sent Ctrl-Break.
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        self.running.append(process)
        return process

    def log(self, name: str) -> str:
        return (self.logs / f"{name}.log").read_text("utf-8", errors="replace")

    def close(self) -> None:
        for process in self.running:
            process.kill()
            process.wait(10)


@pytest.fixture
def processes(services: Services, settings: Settings, tmp_path: Path) -> Iterator[Processes]:
    started = Processes(services.engine, settings, tmp_path)
    try:
        yield started
    finally:
        started.close()


def wait_for(condition: Callable[[], Any], what: str, processes: Processes) -> None:
    deadline = time.monotonic() + DEADLINE_SECONDS
    while not condition():
        if time.monotonic() > deadline:
            logs = {
                path.name: path.read_text("utf-8")[-2000:] for path in processes.logs.glob("*.log")
            }
            pytest.fail(f"timed out waiting for {what}: {logs}")
        time.sleep(0.1)


@pytest.mark.parametrize("point", ["before_stage_commit", "before_outcome_commit"])
def test_a_killed_consumer_recovers_without_loss_or_duplicates(
    services: Services, processes: Processes, point: str
) -> None:
    engine = services.engine

    def rows(sql: str) -> list[Any]:
        with engine.connect() as connection:
            return [tuple(row) for row in connection.execute(text(sql))]

    documents: list[UUID] = [
        services.ingestion.ingest(
            BytesIO(f"# Document {n}\n\nOnly document {n} says this.\n".encode()),
            "upload",
            f"upload://local/{n}.md",
            f"{n}.md",
        ).document_id
        for n in range(3)
    ]
    relay = processes.start("relay", "-m", "ragforge.cli", "events", "relay")
    victim = processes.start("victim", str(WORKER), RAGFORGE_TEST_HANG=point)
    wait_for(lambda: "HANGING" in processes.log("victim"), "the consumer to hang", processes)
    assert "event_dead_lettered" not in processes.log("victim")
    victim.kill()
    victim.wait(10)
    stored = rows("SELECT count(*) FROM embedding_sets")
    assert stored == [(0 if point == "before_stage_commit" else 1,)]

    survivor = processes.start("survivor", "-m", "ragforge.cli", "events", "work")
    pipeline = DocumentPipeline(services)
    wait_for(
        lambda: all(pipeline.status(document).complete for document in documents),
        "every document to complete",
        processes,
    )
    unfinished = (
        "SELECT consumer, status FROM event_deliveries WHERE status <> 'processed' "
        "UNION ALL SELECT topic, 'unpublished' FROM event_outbox WHERE published_at IS NULL"
    )
    wait_for(lambda: rows(unfinished) == [], "every event to be handled", processes)

    # Nothing lost: each consumer handled one event per document. Nothing repeated: each
    # stage succeeded once per document, whatever the killed run left behind.
    per_consumer = rows(
        "SELECT consumer, count(DISTINCT document_id) FROM event_deliveries GROUP BY 1"
    )
    assert sorted(count for _, count in per_consumer) == [3] * 5
    succeeded = rows(
        "SELECT stage, count(*) FROM pipeline_runs WHERE status = 'succeeded' GROUP BY 1"
    )
    assert dict(succeeded) == dict.fromkeys(
        ("ingestion", "normalization", "chunking", "lexical_indexing", "embedding", "indexing"), 3
    )
    assert rows("SELECT count(*) FROM embedding_sets") == [(3,)]
    # Other consumers of the killed process may have been cut short too.
    interrupted = "SELECT sum(interruptions) FROM event_deliveries WHERE consumer = 'embedding'"
    assert rows(interrupted) == [(1,)]
    [(model, model_id)] = rows("SELECT model, model_id FROM embedding_models")
    collection = services.indexing.collection(model, model_id)
    [(chunks,)] = rows("SELECT count(*) FROM chunks")
    assert services.indexing.client.count(collection, exact=True).count == chunks
    assert rows("SELECT count(*) FROM dead_letters") == [(0,)]

    # Asked to stop, both finish cleanly.
    for process in (survivor, relay):
        process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        assert process.wait(20) == 0
