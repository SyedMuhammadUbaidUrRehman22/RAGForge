"""Checks one lakehouse commit with DuckDB and dbt, and builds the analytical models over it.

Every table is loaded as the commit recorded it into schema `raw` of a new DuckDB file, and
`dbt build` runs the project in `dbt/` on that file: data tests of the invariants, then the
models. The file is built in a private directory and moved over the target when the build has
finished, so a reader never sees half of it and a failed run keeps the previous one. A file
whose checks failed is moved too, because it holds the evidence.

dbt is run inside this process. It keeps its settings in module globals, so one build runs at
a time, and what it changes in the rest of the process is undone afterwards. Its messages can
quote data: they are returned in the report and never logged or stored.
"""

import logging
import os
import shutil
import sys
import threading
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from uuid import UUID

import duckdb
import orjson
from pydantic import BaseModel

from ragforge.domain.contracts import LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.lakehouse.store import Lakehouse
from ragforge.processing.stage import Outcome, run_stage, succeed
from ragforge.storage.runs import RunSubject

STAGE = "lakehouse_validation"
PROJECT = Path(__file__).parent / "dbt"
# A DuckDB file of one of these names could not be told apart from a schema inside it.
_SCHEMA_NAMES = frozenset({"main", "raw", "temp", "system"})
_DUCKDB_CONFIG: dict[str, str | bool | int | float | list[str]] = {
    "autoinstall_known_extensions": False
}
_REPORTED_NAMES = 10
_DBT_LOCK = threading.Lock()


class CheckFailure(BaseModel):
    check: str
    """The name of the dbt test or model."""
    status: str
    """`fail` for a violated check, `error` for one that could not run."""
    failures: int | None
    """Rows that violate the test."""
    message: str


class ValidationReport(BaseModel):
    run_id: UUID
    commit_id: int
    models: int
    """Models built. A failed check of an input skips the models that read it."""
    checks: int
    """Data tests and unit tests that ran."""
    failures: list[CheckFailure]
    duckdb_path: str


class LakehouseChecksFailedError(ArtifactIntegrityError):
    """The build finished and found violations; `report` says which."""

    def __init__(self, report: ValidationReport) -> None:
        names = ", ".join(failure.check for failure in report.failures[:_REPORTED_NAMES])
        super().__init__(
            f"{len(report.failures)} lakehouse checks failed on commit {report.commit_id}: {names}"
        )
        self.report = report


class LakehouseValidator:
    def __init__(self, lakehouse: Lakehouse, sleep: Callable[[float], None] = time.sleep) -> None:
        self.lakehouse = lakehouse
        self.sleep = sleep

    def validate(
        self,
        commit: LakehouseCommit | None = None,
        path: Path | None = None,
        correlation_id: UUID | None = None,
    ) -> ValidationReport:
        """Build the DuckDB file of `commit`, by default the newest complete one, and check it.

        Raises `LakehouseChecksFailedError`, which carries the report, when a check fails.
        """

        settings = self.lakehouse.settings
        chosen = commit or self._newest_complete_commit()
        self._require_current_schema(chosen)
        target = (path or settings.lakehouse_duckdb_path).resolve()
        _require_usable_name(target)
        reports: list[ValidationReport] = []

        def attempt(run: UUID, attempt_id: UUID, started: float) -> Outcome:
            report = self._build(run, chosen, target)
            if report.failures:
                raise LakehouseChecksFailedError(report)
            with self.lakehouse.engine.begin() as connection:
                succeed(connection, run, attempt_id, started, "created", target.stat().st_size)
            reports.append(report)
            return "created"

        run_stage(
            self.lakehouse.engine,
            STAGE,
            attempt,
            max_attempts=settings.lakehouse_max_attempts,
            backoff_seconds=settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("corpus", "lakehouse"),
            context={"commit_id": str(chosen.commit_id)},
        )
        return reports[0]

    def _newest_complete_commit(self) -> LakehouseCommit:
        try:
            return self.lakehouse.commit_as_of(datetime.max.replace(tzinfo=UTC))
        except NotFoundError as error:
            raise ConflictError(
                "there is no complete lakehouse commit to validate; run `ragforge lakehouse sync`"
            ) from error

    def _require_current_schema(self, commit: LakehouseCommit) -> None:
        """The models and tests name every current column, so an older table cannot be used."""

        behind = []
        for name, definition in self.lakehouse.definitions.items():
            state = commit.tables.get(name)
            if state is None:
                behind.append(f"{name} is missing")
            elif state.schema_version < definition.version:
                then = definition.at_version(state.schema_version).current_columns()
                known = {column.name for column in then}
                missing = [c.name for c in definition.current_columns() if c.name not in known]
                behind.append(
                    f"{name} is at schema version {state.schema_version} of {definition.version}"
                    + (f" (no column {', '.join(missing)})" if missing else "")
                )
        if behind:
            raise ConflictError(
                f"lakehouse commit {commit.commit_id} is behind the current schema: "
                f"{'; '.join(behind)}; run `ragforge lakehouse evolve` and validate a newer commit"
            )

    def _build(self, run: UUID, commit: LakehouseCommit, target: Path) -> ValidationReport:
        with _workspace(target) as work:
            # The same file name, because DuckDB names the catalog after it.
            built = work / "database" / target.name
            built.parent.mkdir()
            self._load(commit, built)
            results = _build_results(commit, built, work)
            _replace(built, target)
        failures = [
            CheckFailure(
                check=result.node.name,
                status=str(result.status),
                failures=result.failures,
                message=result.message or "",
            )
            for result in results
            if result.status in ("fail", "error")
        ]
        return ValidationReport(
            run_id=run,
            commit_id=commit.commit_id,
            models=sum(r.node.resource_type == "model" and r.status == "success" for r in results),
            checks=sum(
                r.node.resource_type in ("test", "unit_test") and r.status != "skipped"
                for r in results
            ),
            failures=sorted(failures, key=lambda failure: failure.check),
            duckdb_path=str(target),
        )

    def _load(self, commit: LakehouseCommit, database: Path) -> None:
        """Every table as of the commit, in schema `raw`, and the commit itself."""

        try:
            connection = duckdb.connect(str(database), config=_DUCKDB_CONFIG)
            try:
                connection.execute("CREATE SCHEMA raw")
                for name in self.lakehouse.definitions:
                    self.lakehouse.load(connection, commit, name, f"raw.{name}")
                connection.execute(
                    "CREATE TABLE raw.lakehouse_commit (commit_id BIGINT, operation VARCHAR, "
                    "complete BOOLEAN, source_time TIMESTAMPTZ, created_at TIMESTAMPTZ)"
                )
                connection.execute(
                    "INSERT INTO raw.lakehouse_commit VALUES (?, ?, ?, ?, ?)",
                    [
                        commit.commit_id,
                        commit.operation,
                        commit.complete,
                        commit.source_time,
                        commit.created_at,
                    ],
                )
            finally:
                connection.close()
        except duckdb.Error as error:
            raise ConflictError(
                f"DuckDB could not load lakehouse commit {commit.commit_id} "
                f"({type(error).__name__}); check free disk space and memory"
            ) from error


def run_dbt(command: str, database: Path, workdir: Path) -> Any:
    """Run one dbt command of the project on a DuckDB file, writing only below `workdir`.

    Returns dbt's `dbtRunnerResult`. dbt prints and logs nothing.
    """

    arguments = [
        command,
        "--project-dir",
        str(PROJECT),
        "--profiles-dir",
        str(PROJECT),
        "--target-path",
        str(workdir / "target"),
        "--log-path",
        str(workdir / "logs"),
        "--log-level",
        "none",
        "--log-level-file",
        "none",
        "--no-send-anonymous-usage-stats",
        "--no-version-check",
        "--no-partial-parse",
        "--vars",
        orjson.dumps({"duckdb_path": database.as_posix()}).decode(),
    ]
    with _DBT_LOCK, _process_state_kept():
        from dbt.adapters.duckdb.connections import DuckDBConnectionManager
        from dbt.cli.main import dbtRunner

        try:
            return dbtRunner().invoke(arguments)
        finally:
            DuckDBConnectionManager.close_all_connections()  # type: ignore[no-untyped-call]


def _build_results(commit: LakehouseCommit, database: Path, workdir: Path) -> list[Any]:
    outcome = run_dbt("build", database, workdir)
    # dbtRunner returns what it caught, including an interrupt, which must go on.
    if outcome.exception is not None and not isinstance(outcome.exception, Exception):
        raise outcome.exception
    results = list(outcome.result.results) if outcome.result is not None else []
    if not outcome.success and not any(r.status in ("fail", "error") for r in results):
        raise RuntimeError(
            f"dbt could not build lakehouse commit {commit.commit_id}"
        ) from outcome.exception
    return results


@contextmanager
def _process_state_kept() -> Iterator[None]:
    """Undo what importing and running dbt do to the whole process.

    A library dbt uses calls `logging.basicConfig`, colorama can replace the standard streams,
    and several add warning filters. Meanwhile `DBT_` variables are hidden and dbt is kept from
    reading `.env`: a variable such as `DBT_RESOURCE_TYPES` would silently skip every check.
    """

    environment = dict(os.environ)
    streams = sys.stdout, sys.stderr
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    for name in environment:
        if name.startswith("DBT_"):
            del os.environ[name]
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    try:
        with warnings.catch_warnings():
            yield
    finally:
        sys.stdout, sys.stderr = streams
        root.handlers[:] = handlers
        root.setLevel(level)
        for name in set(os.environ) - set(environment):
            del os.environ[name]
        os.environ.update(environment)


@contextmanager
def _workspace(target: Path) -> Iterator[Path]:
    """A private directory beside `target`, so that a file in it can be renamed over it."""

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        work = Path(mkdtemp(dir=target.parent, prefix=".validate-"))
    except OSError as error:
        raise ConflictError(f"cannot write in the directory of {target}") from error
    try:
        yield work
    finally:
        # dbt's compiled files can pass Windows' limit of 260 characters, which only the
        # extended-length form of a path reaches. A plain removal would leave them behind.
        path = str(work)
        if os.name == "nt":
            unc = path.startswith("\\\\")
            path = f"\\\\?\\UNC\\{path[2:]}" if unc else f"\\\\?\\{path}"
        shutil.rmtree(path, ignore_errors=True)


def _require_usable_name(target: Path) -> None:
    """DuckDB names the catalog after the file, and dbt derives that name from the path."""

    # DuckDB stops the name at the first dot; dbt reads the path as a URL.
    if (
        "." in target.stem
        or target.stem.lower() in _SCHEMA_NAMES
        or any(character in str(target) for character in "#?")
    ):
        raise ConflictError(
            f"cannot build {target}: before its extension the file name may not contain a dot "
            f"or be {', '.join(sorted(_SCHEMA_NAMES))}, and the path may not contain '#' or '?'"
        )


def _replace(built: Path, target: Path) -> None:
    try:
        os.replace(built, target)
    except OSError as error:  # Windows refuses to replace a file that is open.
        raise ConflictError(
            f"cannot replace {target}; close the process that has it open and validate again"
        ) from error
    # A write-ahead log left there belongs to the old file and must not be replayed into this one.
    target.with_name(target.name + ".wal").unlink(missing_ok=True)
