"""A closed-loop load generator: N clients, each sending its next request after the last.

It measures what that many clients experience. It does not measure how the system behaves
when requests arrive faster than they are answered: a slow answer delays the client's next
request here, which an independent arrival would not wait for.
"""

import math
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson
import urllib3
from pydantic import BaseModel, Field


class Latency(BaseModel):
    """Milliseconds of the successful requests; percentiles are measured values."""

    mean: float
    p50: float
    p95: float
    p99: float
    max: float


class LoadReport(BaseModel):
    name: str
    concurrency: int
    requests: int
    succeeded: int
    errors: dict[str, int] = Field(default_factory=dict)
    seconds: float
    per_second: float = Field(description="Successful requests per second")
    latency_ms: Latency | None = None

    @property
    def failed(self) -> int:
        return self.requests - self.succeeded


class HttpError(Exception):
    """An answer that is not a success."""

    def __init__(self, status: int) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status


def percentile(ordered: Sequence[float], share: float) -> float:
    """Nearest rank: the smallest value that at least `share` of the values do not exceed."""

    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def summarize(latencies: Sequence[float]) -> Latency | None:
    if not latencies:
        return None
    ordered = sorted(1000 * seconds for seconds in latencies)
    return Latency(
        mean=sum(ordered) / len(ordered),
        p50=percentile(ordered, 0.50),
        p95=percentile(ordered, 0.95),
        p99=percentile(ordered, 0.99),
        max=ordered[-1],
    )


def run_load[T](
    name: str, requests: Sequence[Callable[[], T]], concurrency: int
) -> tuple[LoadReport, list[T]]:
    """Send every request from `concurrency` clients. An error is counted and does not stop it.

    Results of successful requests come back in the order of the requests.
    """

    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    latencies: list[float] = []
    errors: Counter[str] = Counter()
    results: dict[int, T] = {}
    lock = threading.Lock()
    waiting = iter(enumerate(requests))

    def client() -> None:
        while True:
            with lock:
                item = next(waiting, None)
            if item is None:
                return
            index, request = item
            started = time.perf_counter()
            try:
                result = request()
            except Exception as error:
                label = str(error) if isinstance(error, HttpError) else type(error).__name__
                with lock:
                    errors[label] += 1
                continue
            elapsed = time.perf_counter() - started
            with lock:
                latencies.append(elapsed)
                results[index] = result

    started = time.perf_counter()
    with ThreadPoolExecutor(concurrency, thread_name_prefix="load") as pool:
        for finished in [pool.submit(client) for _ in range(min(concurrency, len(requests)))]:
            finished.result()
    seconds = time.perf_counter() - started
    report = LoadReport(
        name=name,
        concurrency=concurrency,
        requests=len(requests),
        succeeded=len(results),
        errors=dict(errors),
        seconds=seconds,
        per_second=len(results) / seconds if seconds else 0.0,
        latency_ms=summarize(latencies),
    )
    return report, [results[index] for index in sorted(results)]


def read_questions(path: Path) -> list[str]:
    """The questions of a retrieval dataset (JSON Lines with a `question` field)."""

    try:
        found = [
            str(orjson.loads(line)["question"])
            for line in path.read_bytes().splitlines()
            if line.strip()
        ]
    except (KeyError, TypeError, orjson.JSONDecodeError) as error:
        raise ValueError(f"{path.name} is not a retrieval dataset") from error
    if not found:
        raise ValueError(f"{path.name} has no questions")
    return found


class HttpTarget:
    """A running RAGForge API. Nothing is retried, so every failure is counted."""

    def __init__(self, url: str, concurrency: int, timeout_seconds: float = 30.0) -> None:
        self.url = url.rstrip("/")
        self.pool = urllib3.PoolManager(
            maxsize=concurrency, retries=False, timeout=urllib3.Timeout(total=timeout_seconds)
        )

    def upload(self, path: Path) -> bytes:
        return self._send(
            "/documents",
            fields={"file": (path.name, path.read_bytes(), "application/octet-stream")},
        )

    def retrieve(self, question: str, method: str) -> bytes:
        return self._send("/retrieve", json={"query": question, "method": method})

    def _send(self, path: str, **body: object) -> bytes:
        answer = self.pool.request("POST", self.url + path, **body)  # type: ignore[arg-type]
        if answer.status >= 400:
            raise HttpError(answer.status)
        return answer.data
