"""PostgreSQL stays the control plane, and the lakehouse stays a copy nothing depends on.

These tests enforce what docs/lakehouse.md and ADR-017 say about responsibilities. They read
the source, so a change that crosses a boundary fails here before it has any effect.
"""

import ast
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).parents[2] / "src" / "ragforge"
LAKEHOUSE = "ragforge.lakehouse"
ENGINES = {"pyiceberg", "pyarrow", "duckdb", "dbt"}
# Adapters start lakehouse work. Observability may count what is pending, from PostgreSQL.
ADAPTERS = {"ragforge.cli", "ragforge.orchestration.definitions"}
WRITES = re.compile(r"\b(?:INSERT\s+INTO|UPDATE|DELETE\s+FROM|TRUNCATE(?:\s+TABLE)?)\s+([\w.]+)")


def modules() -> Iterator[tuple[str, ast.Module]]:
    for path in sorted(ROOT.rglob("*.py")):
        parts = path.relative_to(ROOT.parent).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        yield name, ast.parse(path.read_text(encoding="utf-8"))


def imported(tree: ast.Module) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def test_the_pipeline_never_reads_the_lakehouse() -> None:
    allowed = {f"{LAKEHOUSE}.ledger"}
    for name, tree in modules():
        if name.startswith(LAKEHOUSE) or name in ADAPTERS:
            continue
        uses = {module for module in imported(tree) if module.startswith(LAKEHOUSE)}
        if name == "ragforge.observability.state":
            uses = {m for m in uses if not any(m.startswith(prefix) for prefix in allowed)}
            uses.discard(LAKEHOUSE)
        assert not uses, f"{name} imports {sorted(uses)}"


def test_only_the_lakehouse_package_uses_the_analytical_engines() -> None:
    for name, tree in modules():
        used = {module.partition(".")[0] for module in imported(tree)} & ENGINES
        assert name.startswith(LAKEHOUSE) or not used, f"{name} imports {sorted(used)}"


def test_the_ledger_needs_no_extra() -> None:
    trees = dict(modules())
    for name in (LAKEHOUSE, f"{LAKEHOUSE}.ledger"):
        used = imported(trees[name])
        assert not {module.partition(".")[0] for module in used} & ENGINES
        assert not {m for m in used if m.startswith(LAKEHOUSE)}


def test_lakehouse_code_writes_only_its_own_control_tables() -> None:
    written = set()
    for name, tree in modules():
        if not name.startswith(LAKEHOUSE):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                written.update(WRITES.findall(node.value))
    assert written, "the pattern no longer finds any statement"
    # `raw` is the schema of the DuckDB file that validation builds.
    foreign = {table for table in written if not table.startswith(("lakehouse_", "raw."))}
    assert not foreign, f"lakehouse code writes {sorted(foreign)}"


def test_the_api_works_without_the_lakehouse_extra() -> None:
    code = (
        "import sys\n"
        "sys.modules.update(pyiceberg=None, pyarrow=None, duckdb=None, dbt=None)\n"
        "import ragforge.api.app, ragforge.cli, ragforge.observability.state\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
