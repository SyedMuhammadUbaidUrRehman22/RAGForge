"""Run every stage for local files, one file at a time, with default configurations.

A synchronous convenience for benchmarks, demos, and `ragforge build`. Each file
is ingested and then run through `DocumentPipeline`, so an unchanged corpus is
skipped stage by stage from checkpoints without recording new runs. A quarantine
stops the file's later stages. Dagster runs the same pipeline per document
partition (`ragforge.orchestration.definitions`).
"""

from collections.abc import Iterable
from pathlib import Path

from pydantic import BaseModel

from ragforge.orchestration.pipeline import STAGES, DocumentPipeline, Services

__all__ = ["FileBuild", "Services", "build_files"]


class FileBuild(BaseModel):
    path: str
    document_id: str
    stages: dict[str, str]
    """Outcome of each stage that ran: created, unchanged, quarantined, or skipped."""


def build_files(
    services: Services, files: Iterable[Path], model: str | None = None
) -> list[FileBuild]:
    pipeline = DocumentPipeline(services, model)
    builds = []
    for path in files:
        ingested = services.ingestion.ingest_file(path)
        stages: dict[str, str] = {"ingestion": ingested.outcome}
        for report in pipeline.run(ingested.document_id, STAGES[1:]):
            stages[report.stage] = report.status
        builds.append(
            FileBuild(path=str(path), document_id=str(ingested.document_id), stages=stages)
        )
    return builds
