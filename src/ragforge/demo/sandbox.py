"""A disposable deployment inside the configured services.

It has its own PostgreSQL schema, buckets, Qdrant collections, and topics, all named after
one random ID. Nothing outside those names is written or deleted, so a demonstration is safe
next to a deployment that uses the same servers.
"""

import asyncio
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from contextlib import suppress
from pathlib import Path
from types import TracebackType
from typing import Any
from uuid import uuid4

import orjson
from alembic import command
from alembic.config import Config
from pydantic import SecretStr
from sqlalchemy import make_url, text

from ragforge.config import Settings
from ragforge.storage import qdrant
from ragforge.storage.database import make_engine
from ragforge.storage.objects import make_client

NAME = re.compile(r"^demo_[0-9a-f]{12}$")


def new_name() -> str:
    return "demo_" + uuid4().hex[:12]


def environment(settings: Settings) -> dict[str, str]:
    """The RAGFORGE_* variables that give another process exactly these settings."""

    variables = {}
    for name in Settings.model_fields:
        value: Any = getattr(settings, name)
        if value is None:
            continue
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        elif isinstance(value, bool):
            value = str(value).lower()
        elif isinstance(value, list):
            value = orjson.dumps([item.model_dump() for item in value]).decode()
        variables["RAGFORGE_" + name.upper()] = str(value)
    return variables


def _migrations_directory() -> Path:
    for root in (Path.cwd(), Path(__file__).parents[3]):
        if (root / "migrations" / "env.py").is_file():
            return root / "migrations"
    raise ValueError("the database migrations were not found; run this in the repository")


class Sandbox:
    """Settings for a deployment of its own; `create` makes it and `remove` deletes it."""

    def __init__(self, base: Settings, name: str | None = None) -> None:
        self.base = base
        self.name = name or new_name()
        if not NAME.match(self.name):
            raise ValueError(f"{self.name} is not the name of a demo sandbox")
        self.used_topics = False
        dashed = self.name.replace("_", "-")
        url = make_url(base.database_url).update_query_dict(
            {"options": f"-csearch_path={self.name}"}
        )
        self.settings = base.model_copy(
            update={
                "database_url": url.render_as_string(hide_password=False),
                "bronze_bucket": f"{dashed}-bronze",
                "silver_bucket": f"{dashed}-silver",
                "lakehouse_bucket": f"{dashed}-lakehouse",
                "qdrant_collection_prefix": self.name,
                "events_topic_prefix": dashed,
                "events_enabled": False,
                "default_embedding_model": "hashing@1",
            }
        )

    def create(self) -> None:
        directory = _migrations_directory()
        admin = make_engine(self.base, instrument=False)
        try:
            with admin.begin() as connection:
                connection.execute(text(f'CREATE SCHEMA "{self.name}"'))
        finally:
            admin.dispose()
        engine = make_engine(self.settings, instrument=False)
        try:
            with engine.begin() as connection:
                # Without an ini file, so that Alembic leaves this process's logging alone.
                config = Config()
                config.set_main_option("script_location", str(directory).replace("%", "%%"))
                config.attributes["connection"] = connection
                command.upgrade(config, "head")
        finally:
            engine.dispose()

    def remove(self) -> list[str]:
        """Delete everything the sandbox made. Returns what could not be deleted, and why."""

        problems = []
        for what, delete in (
            ("topics", self._remove_topics),
            ("collections", self._remove_collections),
            ("buckets", self._remove_buckets),
            ("schema", self._remove_schema),
        ):
            try:
                delete()
            except Exception as error:
                problems.append(f"{what}: {type(error).__name__}")
        return problems

    def _remove_topics(self) -> None:
        if not broker_reachable(self.settings):
            if self.used_topics:
                raise ConnectionError("the broker does not answer")
            return
        from aiokafka.admin import AIOKafkaAdminClient

        async def remove() -> None:
            client = AIOKafkaAdminClient(
                bootstrap_servers=self.settings.kafka_bootstrap_servers, request_timeout_ms=5000
            )
            await client.start()
            try:
                prefix = self.settings.events_topic_prefix + "."
                await client.delete_topics(
                    [name for name in await client.list_topics() if name.startswith(prefix)]
                )
            finally:
                await client.close()

        asyncio.run(remove())

    def _remove_collections(self) -> None:
        client = qdrant.make_client(self.settings)
        try:
            for collection in client.get_collections().collections:
                if collection.name.startswith(self.settings.qdrant_collection_prefix + "_"):
                    client.delete_collection(collection.name)
        finally:
            client.close()

    def _remove_buckets(self) -> None:
        client = make_client(self.settings)
        for bucket in (
            self.settings.bronze_bucket,
            self.settings.silver_bucket,
            self.settings.lakehouse_bucket,
        ):
            if client.bucket_exists(bucket):
                for item in client.list_objects(bucket, recursive=True):
                    client.remove_object(bucket, str(item.object_name))
                client.remove_bucket(bucket)

    def _remove_schema(self) -> None:
        admin = make_engine(self.base, instrument=False)
        try:
            with admin.begin() as connection:
                connection.execute(text(f'DROP SCHEMA IF EXISTS "{self.name}" CASCADE'))
        finally:
            admin.dispose()


def streaming_installed() -> bool:
    from importlib.util import find_spec

    return find_spec("aiokafka") is not None


def broker_reachable(settings: Settings) -> bool:
    """Whether a broker answers. False without the `streaming` extra."""

    if not streaming_installed():
        return False
    from aiokafka.admin import AIOKafkaAdminClient
    from aiokafka.errors import KafkaError

    async def connect() -> None:
        client = AIOKafkaAdminClient(
            bootstrap_servers=settings.kafka_bootstrap_servers, request_timeout_ms=5000
        )
        try:
            await client.start()
        finally:
            await client.close()

    try:
        asyncio.run(connect())
    except (KafkaError, OSError, TimeoutError):
        return False
    return True


class Processes:
    """Worker processes of a sandbox, each with its own log file."""

    def __init__(self, settings: Settings, logs: Path) -> None:
        self.logs = logs
        self.environment = {**os.environ, **environment(settings), "PYTHONUTF8": "1"}
        self.running: dict[str, subprocess.Popen[bytes]] = {}
        logs.mkdir(parents=True, exist_ok=True)

    def start(self, name: str, module: str, *arguments: str) -> int:
        """Run `python -m module arguments` and return its process ID."""

        with (self.logs / f"{name}.log").open("wb") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", module, *arguments],
                env=self.environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                # On Windows only a process group of its own can be sent Ctrl-Break.
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        self.running[name] = process
        return process.pid

    def log(self, name: str) -> str:
        return (self.logs / f"{name}.log").read_text("utf-8", errors="replace")

    def kill(self, name: str) -> None:
        """End a process the way a crash does: it gets no chance to finish anything."""

        process = self.running.pop(name)
        process.kill()
        process.wait(10)

    def stop(self, name: str, timeout: float = 30) -> int:
        """Ask a process to finish what it is doing, and return its exit code."""

        process = self.running.pop(name)
        process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
        try:
            return process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(10)
            return -1

    def exited(self) -> list[str]:
        return [name for name, process in self.running.items() if process.poll() is not None]

    def __enter__(self) -> "Processes":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        for name in list(self.running):
            with suppress(Exception):
                self.kill(name)


def wait_until(
    condition: Callable[[], Any], what: str, processes: Processes, timeout: float = 90.0
) -> None:
    """Poll `condition`. A worker that exits meanwhile fails the wait at once."""

    deadline = time.monotonic() + timeout
    while not condition():
        if exited := processes.exited():
            raise RuntimeError(f"{_listed(exited)} stopped while waiting for {what}")
        if time.monotonic() > deadline:
            raise RuntimeError(f"waited {timeout:g} seconds for {what}; see {processes.logs}")
        time.sleep(0.2)


def _listed(names: Iterable[str]) -> str:
    return ", ".join(sorted(names))
