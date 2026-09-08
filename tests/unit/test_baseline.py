"""M0 smoke, configuration, identity, and observability checks."""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from ragforge import __version__
from ragforge.config import Settings
from ragforge.domain.contracts import RetrievalQuery
from ragforge.domain.identity import chunk_id, document_id, version_id
from ragforge.observability import bind_run_context, metrics_response, record_stage


def test_package_smoke() -> None:
    assert __version__ == "0.1.0"


def test_settings_load_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGFORGE_LOG_LEVEL", "DEBUG")
    assert Settings(_env_file=None).log_level == "DEBUG"


def test_identity_is_deterministic_and_configuration_aware() -> None:
    document = document_id("filesystem", "file:///docs/readme.md")
    digest = "a" * 64
    version = version_id(document, digest)

    assert document == document_id("filesystem", "file:///docs/readme.md")
    assert version == version_id(document, digest)
    assert chunk_id(version, "fixed-512", 0) != chunk_id(version, "fixed-256", 0)

    with pytest.raises(ValueError):
        version_id(document, "not-a-sha256")


def test_contract_validation_and_observability() -> None:
    with pytest.raises(ValidationError):
        RetrievalQuery(text="", limit=0)

    correlation_id, run_id = bind_run_context(run_id=uuid4())
    record_stage("smoke", "succeeded", 0.01)
    body, content_type = metrics_response()

    assert correlation_id and run_id
    assert b'ragforge_stage_runs_total{stage="smoke",status="succeeded"}' in body
    assert "text/plain" in content_type
