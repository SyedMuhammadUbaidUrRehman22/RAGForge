"""Command-line entry point for RAGForge."""

from pathlib import Path
from typing import Annotated
from uuid import UUID

import typer

from ragforge.config import get_settings
from ragforge.domain.errors import ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.models import default_registry as default_embedders
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.observability import configure_logging
from ragforge.processing.chunking import (
    DEFAULT_CHUNK_SIZE,
    MAX_CHUNK_SIZE,
    MIN_CHUNK_SIZE,
    ChunkingParameters,
)
from ragforge.processing.chunking import default_registry as default_chunkers
from ragforge.processing.chunking.service import ChunkingService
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


@app.command()
def chunk(
    normalization_id: UUID,
    chunker: str | None = None,
    chunk_size: Annotated[int | None, typer.Option(min=MIN_CHUNK_SIZE, max=MAX_CHUNK_SIZE)] = None,
    overlap: Annotated[int | None, typer.Option(min=0)] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Chunk a Silver artifact (a normalization ID from `reprocess`) into Gold chunks.

    CHUNKER is a name (latest version) or name@version; the default is recursive.
    CHUNK_SIZE defaults to 256 tokens and OVERLAP to an eighth of CHUNK_SIZE.
    Re-running with the same input and configuration does no new work.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    service = ChunkingService.from_settings(settings)
    try:
        result = service.chunk(normalization_id, chunker, chunk_size, overlap, correlation_id)
    except (NotFoundError, ConflictError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        service.engine.dispose()
    typer.echo(result.model_dump_json())


@app.command("chunkers")
def list_chunkers() -> None:
    """List registered chunker versions; the default is marked."""
    for info in default_chunkers().describe():
        typer.echo(info.model_dump_json())


@app.command()
def embed(
    chunk_set_id: UUID,
    model: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Embed every chunk of a chunk set (a chunk_set_id from `chunk`), or quarantine it.

    MODEL is a name (latest version) or name@version; the default is hashing. Vectors
    already stored for the same model and chunk text are reused, not regenerated.
    Re-running with the same input and configuration does no new work.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    service = EmbeddingService.from_settings(settings)
    try:
        result = service.embed(chunk_set_id, model, correlation_id)
    except (NotFoundError, ConflictError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        service.engine.dispose()
    typer.echo(result.model_dump_json())


@app.command("embedders")
def list_embedders() -> None:
    """List embedding models that can be selected; the default is marked."""
    for info in default_embedders(get_settings()).describe():
        typer.echo(info.model_dump_json())


@app.command()
def index(
    embedding_set_id: UUID,
    force: Annotated[bool, typer.Option("--force")] = False,
    correlation_id: UUID | None = None,
) -> None:
    """Write an embedding set's vectors to its model's Qdrant collection.

    Points the collection already holds are not rewritten unless --force is given;
    missing points are restored from PostgreSQL.
    """
    settings = get_settings()
    configure_logging(settings.log_level)
    service = IndexingService.from_settings(settings)
    try:
        result = service.index(embedding_set_id, force, correlation_id)
    except (NotFoundError, ConflictError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        service.engine.dispose()
        service.client.close()
    typer.echo(result.model_dump_json())


@app.command("benchmark-chunking")
def benchmark_chunking(
    paths: Annotated[list[Path], typer.Argument(exists=True)],
    chunk_size: Annotated[int, typer.Option(min=MIN_CHUNK_SIZE, max=MAX_CHUNK_SIZE)] = (
        DEFAULT_CHUNK_SIZE
    ),
    overlap: Annotated[int | None, typer.Option(min=0)] = None,
    repeat: Annotated[int, typer.Option(min=1, max=50)] = 3,
    json_lines: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compare every registered chunker on files or directories, without storage.

    Reports chunk counts and sizes, overlap duplication, where chunks end (paragraph,
    sentence, or mid-word), how many start at a sentence, and throughput.
    """
    from ragforge.evaluation.chunking import benchmark, format_reports, load_corpus

    try:
        parameters = ChunkingParameters.with_defaults(chunk_size, overlap)
        documents, rejected = load_corpus(paths)
        registry = default_chunkers()
        chunkers = [registry.resolve(info.chunker) for info in registry.describe()]
        reports = benchmark(documents, chunkers, parameters, repeat=repeat)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    if rejected:
        typer.echo(f"skipped {len(rejected)} rejected file(s): {', '.join(rejected)}", err=True)
    if json_lines:
        for report in reports:
            typer.echo(report.model_dump_json())
        return
    typer.echo(
        f"{len(documents)} documents, {reports[0].document_tokens} tokens "
        f"({reports[0].tokenizer}), chunk_size={parameters.chunk_size}, "
        f"overlap={parameters.overlap}"
    )
    typer.echo(format_reports(reports))


if __name__ == "__main__":
    app()
