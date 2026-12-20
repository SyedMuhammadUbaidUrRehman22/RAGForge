"""Garbage collection arguments and its place among reconciliation checks."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from ragforge.config import Settings
from ragforge.orchestration.reconciliation import CHECKS, Reconciler
from ragforge.storage.garbage import GarbageCollector


def test_collector_refuses_negative_retention_and_empty_pages() -> None:
    engine = cast(Any, object())
    with pytest.raises(ValueError):
        GarbageCollector(engine, retention_seconds=-1)
    with pytest.raises(ValueError):
        GarbageCollector(engine, retention_seconds=0, page_size=0)
    assert GarbageCollector(engine, retention_seconds=0).page_size > 0


def test_garbage_runs_last_and_defaults_to_a_week() -> None:
    # Stale points are purged by the vectors check before their sets are collected.
    assert CHECKS[-1] == "garbage"
    assert Settings.model_fields["garbage_retention_seconds"].default == 7 * 86400


def test_negative_retention_is_refused_before_a_run_is_recorded() -> None:
    # No engine: reaching the database would raise AttributeError instead.
    reconciler = Reconciler(cast(Any, SimpleNamespace()), Settings())
    with pytest.raises(ValueError, match="garbage_retention_seconds"):
        reconciler.reconcile(checks=["garbage"], garbage_retention_seconds=-1)
