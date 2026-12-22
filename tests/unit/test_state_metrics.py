"""State metrics collector: exposed names, failure handling, caching, and registration."""

from types import TracebackType
from typing import Any

import pytest
from prometheus_client import generate_latest
from prometheus_client.registry import CollectorRegistry
from structlog.testing import capture_logs

from ragforge.config import Settings
from ragforge.observability import state
from ragforge.observability.state import (
    BACKLOG_STAGES,
    KNOWN_STAGES,
    STATE_METRICS,
    StateCollector,
    register_state_metrics,
    unregister_state_metrics,
)

SECRET = "postgresql+psycopg://ragforge:hunter2-secret@db.internal:5432/ragforge"


class FakeConnection:
    def __init__(self, engine: "FakeEngine") -> None:
        self.engine = engine

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        return None

    def execute(self, *args: Any, **kwargs: Any) -> None:
        self.engine.statements += 1


class FakeEngine:
    """Counts connections; optionally fails like an unreachable database."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.connections = 0
        self.statements = 0

    def connect(self) -> FakeConnection:
        self.connections += 1
        if self.fail:
            raise ConnectionError(f"could not connect to {SECRET}")
        return FakeConnection(self)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def populated(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every query return data for every stage and kind."""

    stages = {*KNOWN_STAGES, "unknown"}
    operations = state._Operations(
        runs={(stage, status): 2 for stage in stages for status in ("succeeded", "failed")},
        running={stage: 1 for stage in stages},
        stalled={stage: 1 for stage in stages},
        oldest={stage: 5.0 for stage in stages},
        last_success={stage: 1.7e9 for stage in stages},
        open_failures={stage: 1 for stage in stages},
        attempts={(stage, status): 3 for stage in stages for status in ("succeeded", "failed")},
        retries={stage: 1 for stage in stages},
        quarantine={stage: 1 for stage in stages},
        documents={"active": 2, "deleted": 1},
        backlog={stage: 1 for stage in BACKLOG_STAGES},
        lakehouse=state._Lakehouse(
            commits={"retained": 2, "expired": 1},
            source_time=1.7e9,
            tables={table: state._TableSize(1, 1, 10) for table in state.LAKEHOUSE_TABLES},
            pins={"pinned": 1},
        ),
        serving_model="hashing@1",
        migrations={"building": 1},
        migration_documents={"pending": 3},
    )
    storage = state._Storage(
        {kind: 1 for kind in state.RECORD_KINDS},
        {layer: 10 for layer in state.LAYERS},
        {"chunks": 1},
    )
    monkeypatch.setattr(StateCollector, "_load_operations", lambda self, connection: operations)
    monkeypatch.setattr(state, "_load_storage", lambda connection: storage)


def sample_names(registry_or_collector: StateCollector) -> set[str]:
    return {sample.name for family in registry_or_collector.collect() for sample in family.samples}


def settings() -> Settings:
    return Settings(_env_file=None)


def test_state_metrics_lists_exactly_the_exposed_sample_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated(monkeypatch)
    collector = StateCollector(FakeEngine(), settings())  # type: ignore[arg-type]
    assert sample_names(collector) == set(STATE_METRICS)
    described = {
        family.name + ("_total" if family.type == "counter" else "")
        for family in collector.describe()
    }
    assert described == set(STATE_METRICS)


def test_known_stages_cover_the_pipeline() -> None:
    from ragforge.orchestration.pipeline import STAGES

    lakehouse = {
        f"lakehouse_{operation}"
        for operation in ("sync", "evolution", "backfill", "maintenance", "validation")
    }
    assert set(STAGES) | {"reconciliation"} | lakehouse == set(KNOWN_STAGES)


def test_lakehouse_table_series_cover_the_iceberg_tables() -> None:
    pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")
    from ragforge.lakehouse.tables import TABLES

    assert tuple(table.name for table in TABLES) == state.LAKEHOUSE_TABLES


def test_describe_does_not_touch_the_engine() -> None:
    engine = FakeEngine()
    collector = StateCollector(engine, settings())  # type: ignore[arg-type]
    assert len(list(collector.describe())) == len(STATE_METRICS)
    assert (engine.connections, engine.statements) == (0, 0)
    registry = CollectorRegistry()
    registry.register(collector)
    assert engine.connections == 0


def test_database_failure_yields_only_scrape_success_zero_and_never_logs_the_dsn() -> None:
    engine = FakeEngine(fail=True)
    collector = StateCollector(engine, settings())  # type: ignore[arg-type]
    with capture_logs() as logs:
        families = list(collector.collect())
        list(collector.collect())
    assert [family.name for family in families] == [
        "ragforge_state_scrape_success",
        "ragforge_state_scrape_duration_seconds",
    ]
    assert families[0].samples[0].value == 0
    assert families[1].samples[0].value >= 0
    warnings = [entry for entry in logs if entry["log_level"] == "warning"]
    assert len(warnings) == 1
    assert "hunter2" not in repr(logs) and "db.internal" not in repr(logs)
    assert warnings[0]["error_type"] == "ConnectionError"


def test_recovery_after_failure_logs_again_on_the_next_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated(monkeypatch)
    engine = FakeEngine(fail=True)
    clock = Clock()
    collector = StateCollector(engine, settings(), clock=clock)  # type: ignore[arg-type]
    with capture_logs() as logs:
        list(collector.collect())
        engine.fail = False
        clock.now += 10
        assert next(iter(collector.collect())).samples[0].value == 1
        engine.fail = True
        clock.now += 1000
        list(collector.collect())
    assert len([entry for entry in logs if entry["log_level"] == "warning"]) == 2


def test_results_are_cached_until_the_clock_passes_the_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated(monkeypatch)
    engine = FakeEngine()
    clock = Clock()
    collector = StateCollector(
        engine,  # type: ignore[arg-type]
        settings(),
        cache_seconds=5,
        storage_cache_seconds=30,
        clock=clock,
    )
    list(collector.collect())
    list(collector.collect())
    assert engine.connections == 1
    clock.now += 4.9
    list(collector.collect())
    assert engine.connections == 1
    clock.now += 0.2
    list(collector.collect())
    assert engine.connections == 2
    clock.now += 25
    list(collector.collect())
    assert engine.connections == 3  # one refresh at 5 s, one at 30 s


def test_failures_are_cached_too(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = FakeEngine(fail=True)
    clock = Clock()
    collector = StateCollector(engine, settings(), cache_seconds=5, clock=clock)  # type: ignore[arg-type]
    for _ in range(3):
        list(collector.collect())
    assert engine.connections == 1
    clock.now += 6
    list(collector.collect())
    assert engine.connections == 2


def test_register_twice_on_a_fresh_registry_replaces_the_collector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    populated(monkeypatch)
    registry = CollectorRegistry()
    first = register_state_metrics(FakeEngine(), settings(), registry)  # type: ignore[arg-type]
    second = register_state_metrics(FakeEngine(), settings(), registry)  # type: ignore[arg-type]
    assert first is not second
    output = generate_latest(registry).decode()
    assert output.count("# TYPE ragforge_state_scrape_success gauge") == 1
    assert 'ragforge_backlog_documents{stage="normalization"} 1.0' in output
    unregister_state_metrics(registry)
    unregister_state_metrics(registry)
    assert generate_latest(registry) == b""
    register_state_metrics(FakeEngine(), settings(), registry)  # type: ignore[arg-type]
    assert b"ragforge_state_scrape_success" in generate_latest(registry)
