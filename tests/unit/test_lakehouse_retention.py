"""Which lakehouse commits retention keeps."""

from datetime import UTC, datetime, timedelta

import pytest

pytest.importorskip("pyiceberg", reason="needs the lakehouse extra")

from ragforge.lakehouse.maintenance import CommitAge, commits_to_expire

NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)


def days_ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def commit(
    number: int,
    age: float,
    *,
    complete: bool = True,
    made: float | None = None,
    expired: bool = False,
) -> CommitAge:
    created = days_ago(age if made is None else made)
    return CommitAge(number, complete, days_ago(age), created, expired)


def expire(
    commits: list[CommitAge],
    days: float,
    pinned: set[int] | None = None,
    exporting: set[int] | None = None,
) -> list[int]:
    return commits_to_expire(commits, days_ago(days), pinned or set(), exporting or set())


def test_an_empty_history_has_nothing_to_expire() -> None:
    assert expire([], 0) == []


def test_without_retention_only_the_head_is_kept() -> None:
    assert expire([commit(1, 3), commit(2, 2), commit(3, 1)], 0) == [1, 2]


def test_the_head_is_kept_however_old_it_is() -> None:
    assert expire([commit(1, 400)], 30) == []


def test_commits_that_read_or_were_made_within_the_retention_are_kept() -> None:
    commits = [
        commit(1, 40),
        commit(2, 35),
        commit(3, 40, made=1),  # such as a compaction: old data, committed yesterday
        commit(4, 10),
        commit(5, 1),
    ]
    assert expire(commits, 30) == [1, 2]


def test_the_commit_that_answers_as_of_the_cutoff_is_kept() -> None:
    commits = [commit(1, 50), commit(2, 40), commit(3, 35, complete=False), commit(4, 1)]
    # Commit 3 is newer than 2 but incomplete, so "as of 30 days ago" is commit 2.
    assert expire(commits, 30) == [1, 3]


def test_pinned_commits_are_kept() -> None:
    commits = [commit(1, 50), commit(2, 40), commit(3, 1)]
    assert expire(commits, 0, pinned={1}) == [2]


def test_an_exported_evaluation_without_a_pin_keeps_the_commits_around_its_export() -> None:
    commits = [
        commit(1, 9),
        commit(2, 8),
        commit(3, 7, complete=False),
        commit(4, 6, complete=False),  # the export itself
        commit(5, 5, complete=False),
        commit(6, 4),
        commit(7, 3),
        commit(8, 2),
    ]
    # 2 is the complete commit before the export and 6 the first one after it.
    assert expire(commits, 0, exporting={4}) == [1, 3, 5, 7]


def test_expired_commits_are_neither_expired_again_nor_chosen() -> None:
    commits = [commit(1, 9), commit(2, 8, expired=True), commit(3, 7), commit(4, 6)]
    assert expire(commits, 0, exporting={3}) == []
