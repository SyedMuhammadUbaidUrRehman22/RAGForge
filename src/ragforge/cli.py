"""Command-line entry point for RAGForge."""

from pathlib import Path
from uuid import UUID

import typer

from ragforge.config import get_settings
from ragforge.ingestion.service import IngestionService
from ragforge.observability import configure_logging

app = typer.Typer(help="RAGForge data infrastructure commands.")


@app.callback()
def main() -> None:
    """Run RAGForge commands."""


@app.command()
def version() -> None:
    """Print the installed RAGForge version."""
    from ragforge import __version__

    typer.echo(__version__)


@app.command()
def ingest(path: Path, correlation_id: UUID | None = None) -> None:
    """Ingest one Markdown, HTML, PDF, or TXT file into Bronze storage."""
    settings = get_settings()
    configure_logging(settings.log_level)
    service = IngestionService.from_settings(settings)
    try:
        typer.echo(service.ingest_file(path, correlation_id).model_dump_json())
    finally:
        service.engine.dispose()


@app.command("delete")
def delete_document(document_id: UUID) -> None:
    """Mark a document deleted while retaining its versions and original bytes."""
    service = IngestionService.from_settings(get_settings())
    try:
        typer.echo(service.delete_document(document_id).model_dump_json())
    finally:
        service.engine.dispose()


if __name__ == "__main__":
    app()
