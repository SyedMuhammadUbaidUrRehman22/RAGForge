"""Dashboards, alert rules, and runbooks must agree with the metrics the code exports.

The assets under `infrastructure/` and `docs/runbooks/` are plain files, so nothing else
notices when a metric is renamed or a dashboard references one that never existed.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from prometheus_client import REGISTRY

import ragforge.observability as observability
from ragforge.observability import state

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[2]
INFRASTRUCTURE = ROOT / "infrastructure"
DASHBOARDS = sorted((INFRASTRUCTURE / "grafana" / "dashboards").glob("*.json"))
RULE_FILES = sorted((INFRASTRUCTURE / "prometheus" / "rules").glob("*.yml"))
RUNBOOKS = ROOT / "docs" / "runbooks"

STANDARD_METRICS = {"up"}
PROMQL_KEYWORDS = {
    "and",
    "or",
    "unless",
    "by",
    "without",
    "on",
    "ignoring",
    "group_left",
    "group_right",
    "bool",
    "offset",
    "inf",
    "nan",
}
_STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|`[^`]*`')
_BRACES = re.compile(r"\{[^{}]*\}")
_RANGE = re.compile(r"\[[^\]]*\]")
_GRAFANA_VARIABLE = re.compile(r"\$\{[^}]*\}|\$\w+")
_LABEL_CLAUSE = re.compile(r"\b(?:by|without|on|ignoring|group_left|group_right)\s*\([^)]*\)")
_DURATION = re.compile(r"\b\d+(?:ms|[smhdwy])+\b")
_IDENTIFIER = re.compile(r"[A-Za-z_:][A-Za-z0-9_:]*")


def in_process_metric_names() -> set[str]:
    """Every sample name the in-process collectors can expose, with all suffixes."""

    names: set[str] = set()
    for family in REGISTRY.collect():
        if not family.name.startswith("ragforge_"):
            continue
        base = family.name
        names.add(base)
        if family.type == "counter":
            names |= {f"{base}_total", f"{base}_created"}
        elif family.type == "histogram":
            names |= {f"{base}_{suffix}" for suffix in ("bucket", "sum", "count", "created")}
        elif family.type == "gauge":
            names.add(f"{base}_created")
    return names


def load_rule_groups() -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for path in RULE_FILES:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(document, dict) and document.get("groups"), path
        groups.extend(document["groups"])
    return groups


def rules(kind: str) -> list[dict[str, Any]]:
    return [rule for group in load_rule_groups() for rule in group["rules"] if kind in rule]


def known_metric_names() -> set[str]:
    recorded = {rule["record"] for rule in rules("record")}
    return in_process_metric_names() | set(state.STATE_METRICS) | recorded | STANDARD_METRICS


def metric_names_in(expr: str) -> set[str]:
    """The metric names a PromQL expression selects, ignoring labels, functions, and variables."""

    stripped = _STRING.sub(" ", expr)
    stripped = _BRACES.sub(" ", stripped)
    stripped = _RANGE.sub(" ", stripped)
    stripped = _GRAFANA_VARIABLE.sub(" ", stripped)
    stripped = _LABEL_CLAUSE.sub(" ", stripped)
    stripped = _DURATION.sub(" ", stripped)
    names = set()
    for match in _IDENTIFIER.finditer(stripped):
        following = stripped[match.end() :].lstrip()
        if following.startswith("("):
            continue  # a function
        if match.group().lower() in PROMQL_KEYWORDS:
            continue
        names.add(match.group())
    return names


def dashboard_panels(dashboard: dict[str, Any]) -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = []
    for panel in dashboard["panels"]:
        panels.append(panel)
        panels.extend(panel.get("panels", []))
    return panels


def load_dashboards() -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in DASHBOARDS]


def test_metric_name_extraction() -> None:
    expr = (
        "histogram_quantile(0.95, sum by (le, route)"
        ' (rate(a_seconds_bucket{route=~"x|y"}[$__rate_interval])))'
        " / on (stage) group_left b:ratio unless c offset 5m"
    )
    assert metric_names_in(expr) == {"a_seconds_bucket", "b:ratio", "c"}


def test_there_are_dashboards_and_rules() -> None:
    assert {path.name for path in DASHBOARDS} >= {"ragforge-service.json", "ragforge-pipeline.json"}
    assert {path.name for path in RULE_FILES} >= {"alerts.yml", "recording.yml"}


def test_dashboards_parse_and_have_unique_uids() -> None:
    dashboards = load_dashboards()
    uids = [dashboard["uid"] for dashboard in dashboards]
    assert all(uids)
    assert len(set(uids)) == len(uids)
    titles = [dashboard["title"] for dashboard in dashboards]
    assert len(set(titles)) == len(titles)
    for dashboard in dashboards:
        ids = [panel["id"] for panel in dashboard_panels(dashboard)]
        assert len(set(ids)) == len(ids), dashboard["uid"]


def test_dashboard_datasources_are_provisioned() -> None:
    provisioned = yaml.safe_load(
        (INFRASTRUCTURE / "grafana/provisioning/datasources/datasources.yml").read_text("utf-8")
    )
    uids = {source["uid"] for source in provisioned["datasources"]}
    assert {"prometheus", "jaeger"} <= uids
    for dashboard in load_dashboards():
        for panel in dashboard_panels(dashboard):
            for source in [panel.get("datasource")] + [
                t.get("datasource") for t in panel.get("targets", [])
            ]:
                if source is not None:
                    assert source["uid"] in uids | {"-- Grafana --"}, panel["title"]


def test_dashboard_expressions_use_only_exported_metrics() -> None:
    known = known_metric_names()
    checked = 0
    for dashboard in load_dashboards():
        for panel in dashboard_panels(dashboard):
            for target in panel.get("targets", []):
                unknown = metric_names_in(target["expr"]) - known
                assert not unknown, f"{dashboard['uid']} / {panel['title']}: {sorted(unknown)}"
                checked += 1
    assert checked > 40


def test_rule_expressions_use_only_exported_metrics() -> None:
    known = known_metric_names()
    for rule in rules("record") + rules("alert"):
        unknown = metric_names_in(rule["expr"]) - known
        assert not unknown, f"{rule.get('alert') or rule['record']}: {sorted(unknown)}"


def test_recording_rule_names_are_unique() -> None:
    names = [rule["record"] for rule in rules("record")]
    assert len(set(names)) == len(names)


def test_every_alert_is_complete_and_has_a_runbook() -> None:
    alerts = rules("alert")
    assert len({rule["alert"] for rule in alerts}) == len(alerts)
    assert len(alerts) >= 10
    for rule in alerts:
        name = rule["alert"]
        assert rule["labels"]["severity"] in {"critical", "warning", "info"}, name
        assert rule.get("for"), name
        for annotation in ("summary", "description", "runbook_url"):
            assert rule["annotations"].get(annotation), f"{name} lacks {annotation}"
        url = rule["annotations"]["runbook_url"]
        assert "docs/runbooks/" in url, name
        assert (RUNBOOKS / url.split("docs/runbooks/")[-1]).is_file(), f"{name}: {url}"


def test_the_three_required_runbooks_exist_and_are_indexed() -> None:
    index = (RUNBOOKS / "README.md").read_text(encoding="utf-8")
    for name in ("service-unavailable", "high-failure-rate", "stalled-work", "quarantine-spike"):
        assert (RUNBOOKS / f"{name}.md").is_file()
        assert f"{name}.md" in index


def test_every_runbook_names_its_alerts() -> None:
    alerts_by_runbook: dict[str, set[str]] = {}
    for rule in rules("alert"):
        file_name = rule["annotations"]["runbook_url"].split("docs/runbooks/")[-1]
        alerts_by_runbook.setdefault(file_name, set()).add(rule["alert"])
    for file_name, names in alerts_by_runbook.items():
        text = (RUNBOOKS / file_name).read_text(encoding="utf-8")
        for name in names:
            assert name in text, f"{file_name} does not mention {name}"


def test_every_alert_has_a_promtool_test() -> None:
    tested: set[str] = set()
    for path in sorted((INFRASTRUCTURE / "prometheus" / "tests").glob("*.yml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for case in document["tests"]:
            tested |= {check["alertname"] for check in case.get("alert_rule_test", [])}
    assert {rule["alert"] for rule in rules("alert")} <= tested


def test_prometheus_config_references_its_rules_and_the_api_job() -> None:
    config = yaml.safe_load((INFRASTRUCTURE / "prometheus/prometheus.yml").read_text("utf-8"))
    jobs = {job["job_name"] for job in config["scrape_configs"]}
    assert {"ragforge-api", "prometheus", "alertmanager"} <= jobs
    alertmanager = yaml.safe_load(
        (INFRASTRUCTURE / "alertmanager/alertmanager.yml").read_text("utf-8")
    )
    assert alertmanager["route"]["group_by"] == ["alertname", "stage"]


def test_observability_compose_services_are_pinned_and_opt_in() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    for name in ("prometheus", "alertmanager", "grafana", "jaeger"):
        service = services[name]
        assert service["profiles"] == ["observability"], name
        image = service["image"]
        assert not image.endswith(":latest") and ":" in image.split("@")[0], name
        assert "@sha256:" in image, name
        assert "healthcheck" in service, name
    assert "profiles" not in services["postgres"]


def test_metric_catalog_is_the_one_the_assets_assume() -> None:
    assert observability.HTTP_REQUESTS is not None
    assert {
        "ragforge_http_requests_total",
        "ragforge_model_inputs_total",
    } <= in_process_metric_names()
    assert {"ragforge_pipeline_runs_finished_total", "ragforge_backlog_documents"} <= set(
        state.STATE_METRICS
    )
