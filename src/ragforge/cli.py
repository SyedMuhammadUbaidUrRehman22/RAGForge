"""Command-line entry point for RAGForge."""

from pathlib import Path
from uuid import UUID

import typer

from ragforge.config import get_settings
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.ingestion.service import IngestionService
from ragforge.observability import configure_logging
from ragforge.processing.parsers import default_registry
from ragforge.processing.service import NormalizationService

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


@app.command()
def reprocess(
    document_id: UUID,
    version_id: UUID | None = None,
    parser: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Normalize a version (current by default) into Silver, or quarantine it.

    PARSER is a name (latest version) or name@version; the default follows the MIME type.
    Re-running with the same input and configuration does no new work.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    service = NormalizationService.from_settings(settings)
    try:
        result = service.normalize(document_id, version_id, parser, correlation_id)
    except (NotFoundError, ConflictError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        service.engine.dispose()
    typer.echo(result.model_dump_json())


@app.command("parsers")
def list_parsers() -> None:
    """List registered parser versions and the MIME types they handle by default."""
    for info in default_registry().describe():
        typer.echo(info.model_dump_json())


if __name__ == "__main__":
    app()
