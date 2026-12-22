"""Command-line entry point for RAGForge."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any
from uuid import UUID, uuid4

import orjson
import structlog
import typer

from ragforge.config import Settings, get_settings
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.embeddings.indexing import IndexingService
from ragforge.embeddings.models import default_registry as default_embedders
from ragforge.embeddings.service import EmbeddingService
from ragforge.ingestion.service import IngestionService
from ragforge.observability import configure_logging
from ragforge.observability.tracing import (
    configure_tracing,
    correlation_scope,
    flush_tracing,
    span,
    trace_id_of,
)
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
from ragforge.retrieval.lexical import LexicalIndexService
from ragforge.retrieval.rerankers import default_registry as default_rerankers
from ragforge.retrieval.service import RetrievalRequest, RetrievalService
from ragforge.storage.database import make_engine

if TYPE_CHECKING:
    from ragforge.lakehouse.store import Lakehouse
    from ragforge.orchestration.model_migration import ModelMigrations, ServingChange

app = typer.Typer(help="RAGForge data infrastructure commands.")
events_app = typer.Typer(help="Event-driven processing: relay, consumers, and dead letters.")
app.add_typer(events_app, name="events")
models_app = typer.Typer(help="Embedding models: which one serves, and migrating to another.")
app.add_typer(models_app, name="models")
lakehouse_app = typer.Typer(
    help="Iceberg lakehouse: export, time travel, evolution, and maintenance."
)
app.add_typer(lakehouse_app, name="lakehouse")
demo_app = typer.Typer(help="Demo corpus, load generator, and the scripted showcase.")
app.add_typer(demo_app, name="demo")
logger = structlog.get_logger()


@contextmanager
def traced(command: str, settings: Settings, correlation_id: UUID | None = None) -> Iterator[UUID]:
    """Run one command as one trace.

    The correlation ID is `--correlation-id` or a fresh UUID; it is the trace ID of the
    `cli.<command>` span and of every span below it, the correlation of every run the
    command records, and the `correlation_id` of its log lines (the first, at debug
    level, also names the trace). Spans are flushed before the process exits.
    """

    configure_logging(settings.log_level)
    configure_tracing(settings)
    correlation = correlation_id or uuid4()
    try:
        with correlation_scope(correlation), span(f"cli.{command}", {"cli.command": command}):
            logger.debug("cli_command", command=command, trace_id=trace_id_of(correlation))
            yield correlation
    finally:
        flush_tracing()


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
    with traced("ingest", settings, correlation_id) as correlation:
        service = IngestionService.from_settings(settings)
        try:
            typer.echo(service.ingest_file(path, correlation).model_dump_json())
        finally:
            service.engine.dispose()


@app.command("delete")
def delete_document(document_id: UUID) -> None:
    """Mark a document deleted while retaining its versions and original bytes."""
    settings = get_settings()
    with traced("delete", settings):
        service = IngestionService.from_settings(settings)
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
    with traced("reprocess", settings, correlation_id) as correlation:
        service = NormalizationService.from_settings(settings)
        try:
            result = service.normalize(document_id, version_id, parser, correlation)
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
    with traced("chunk", settings, correlation_id) as correlation:
        service = ChunkingService.from_settings(settings)
        try:
            result = service.chunk(normalization_id, chunker, chunk_size, overlap, correlation)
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

    MODEL is a name (latest version) or name@version; the default is the one that serves. Vectors
    already stored for the same model and chunk text are reused, not regenerated.
    Re-running with the same input and configuration does no new work.
    """
    settings = get_settings()
    with traced("embed", settings, correlation_id) as correlation:
        service = EmbeddingService.from_settings(settings)
        try:
            result = service.embed(chunk_set_id, model, correlation)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            service.engine.dispose()
    typer.echo(result.model_dump_json())


@app.command("embedders")
def list_embedders() -> None:
    """List embedding models that can be selected; the configured default is marked.

    `ragforge models list` shows which one serves, which a promotion can change.
    """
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
    with traced("index", settings, correlation_id) as correlation:
        service = IndexingService.from_settings(settings)
        try:
            result = service.index(embedding_set_id, force, correlation)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            service.engine.dispose()
            service.client.close()
    typer.echo(result.model_dump_json())


@app.command("lexical-index")
def lexical_index(chunk_set_id: UUID, correlation_id: UUID | None = None) -> None:
    """Record BM25 postings for a chunk set; texts indexed before are reused."""
    settings = get_settings()
    with traced("lexical-index", settings, correlation_id) as correlation:
        service = LexicalIndexService.from_settings(settings)
        try:
            result = service.index(chunk_set_id, correlation)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            service.engine.dispose()
    typer.echo(result.model_dump_json())


@app.command()
def build(
    paths: Annotated[list[Path], typer.Argument(exists=True)],
    model: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Run every stage with default configurations for files or directories.

    Ingests, normalizes, chunks, lexically indexes, embeds, and indexes each file,
    printing one JSON line per file. Unchanged files do no new work.
    """
    from ragforge.evaluation.chunking import corpus_files
    from ragforge.orchestration.sequential import Services, build_files

    settings = get_settings()
    with traced("build", settings, correlation_id):
        services = Services.from_settings(settings)
        try:
            # Every stage run inside the scope records the command's correlation ID.
            builds = build_files(services, corpus_files(paths), model)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            services.close()
    for result in builds:
        typer.echo(result.model_dump_json())


@app.command()
def status(document_id: UUID, model: str | None = None) -> None:
    """Print each stage's checkpoint for a document's current version."""
    from ragforge.orchestration.pipeline import DocumentPipeline, Services

    settings = get_settings()
    with traced("status", settings):
        services = Services.from_settings(settings)
        try:
            typer.echo(DocumentPipeline(services, model).status(document_id).model_dump_json())
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            services.close()


@app.command()
def backfill(
    document_ids: Annotated[list[UUID] | None, typer.Argument()] = None,
    day: Annotated[
        str | None, typer.Option("--date", help="UTC day (YYYY-MM-DD) of first ingestion")
    ] = None,
    every: Annotated[bool, typer.Option("--all", help="Every active document")] = False,
    stage: Annotated[
        list[str] | None, typer.Option(help="Stages to run (repeatable); default all but ingestion")
    ] = None,
    refresh_sources: Annotated[
        bool, typer.Option(help="Re-read filesystem sources before processing")
    ] = False,
    model: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Run or resume stages for documents, a day's documents, or every document.

    Finished stages are skipped from checkpoints, so a backfill is safe to repeat
    and to run alongside Dagster. Prints one JSON line per stage that ran; exits 1
    when any document failed, after processing the rest.
    """
    from datetime import UTC, date, datetime, timedelta

    from ragforge.orchestration.pipeline import STAGES, DocumentPipeline, Services, Stage

    if sum((bool(document_ids), day is not None, every)) != 1:
        typer.echo("error: give document IDs, --date, or --all", err=True)
        raise typer.Exit(2)
    unknown = set(stage or ()) - set(STAGES)
    if unknown:
        typer.echo(f"error: unknown stages {', '.join(sorted(unknown))}", err=True)
        raise typer.Exit(2)
    if stage:
        stages: tuple[Stage, ...] = tuple(s for s in STAGES if s in set(stage))
    else:
        stages = STAGES if refresh_sources else STAGES[1:]
    settings = get_settings()
    failed = 0
    documents: list[UUID] = []
    with traced("backfill", settings, correlation_id) as correlation:
        services = Services.from_settings(settings)
        pipeline = DocumentPipeline(services, model)
        try:
            if day is not None:
                try:
                    start = datetime.combine(date.fromisoformat(day), datetime.min.time(), UTC)
                except ValueError as error:
                    typer.echo(f"error: {error}", err=True)
                    raise typer.Exit(2) from error
                documents = pipeline.documents_created_between(start, start + timedelta(days=1))
            elif every:
                documents = [
                    change.document_id
                    for change in pipeline.changes(None, limit=1_000_000)
                    if change.lifecycle_state == "active"
                ]
            else:
                documents = list(document_ids or [])
            for document in documents:
                try:
                    for report in pipeline.run(document, stages, correlation):
                        typer.echo(report.model_dump_json())
                except Exception as error:
                    failed += 1
                    typer.echo(f"error: document {document}: {type(error).__name__}", err=True)
        finally:
            services.close()
    if failed:
        typer.echo(f"{failed} of {len(documents)} documents failed", err=True)
        raise typer.Exit(1)


@app.command()
def reconcile(
    repair: Annotated[bool, typer.Option(help="Repair what is found; default reports")] = False,
    check: Annotated[
        list[str] | None,
        typer.Option(help="runs, objects, lexical, vectors, garbage (repeatable)"),
    ] = None,
    abandoned_after: Annotated[
        int | None, typer.Option(min=0, help="Seconds a running run may last")
    ] = None,
    garbage_retention: Annotated[
        int | None, typer.Option(min=0, help="Seconds an inactive set is kept before collection")
    ] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Compare metadata with objects, postings, and vectors; optionally repair drift.

    The garbage check finds sets of deleted documents and superseded versions,
    and the vectors and postings no retained set uses; repair deletes them.

    Prints the report as JSON. Exits 1 when findings remain unrepaired.
    """
    from ragforge.orchestration.pipeline import Services
    from ragforge.orchestration.reconciliation import CHECKS, Check, Reconciler

    unknown = set(check or ()) - set(CHECKS)
    if unknown:
        typer.echo(f"error: unknown checks {', '.join(sorted(unknown))}", err=True)
        raise typer.Exit(2)
    settings = get_settings()
    with traced("reconcile", settings, correlation_id) as correlation:
        services = Services.from_settings(settings)
        try:
            checks: list[Check] = [c for c in CHECKS if c in set(check or CHECKS)]
            report = Reconciler(services, settings).reconcile(
                repair=repair,
                checks=checks,
                abandoned_after_seconds=abandoned_after,
                garbage_retention_seconds=garbage_retention,
                correlation_id=correlation,
            )
        finally:
            services.close()
    typer.echo(report.model_dump_json())
    if report.repaired_count < report.finding_count:
        raise typer.Exit(1)


@app.command()
def runs(
    document_id: Annotated[UUID | None, typer.Option("--document")] = None,
    correlation_id: UUID | None = None,
    stage: str | None = None,
    run_status: Annotated[str | None, typer.Option("--status")] = None,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 20,
) -> None:
    """Print recent runs with their attempts, one JSON line each, newest first."""

    from ragforge.orchestration.history import RunHistory

    settings = get_settings()
    with traced("runs", settings):
        engine = make_engine(settings)
        try:
            found = RunHistory(engine).runs(
                correlation_id=correlation_id,
                document_id=document_id,
                stage=stage,
                status=run_status,
                limit=limit,
            )
        finally:
            engine.dispose()
    for run in found:
        typer.echo(run.model_dump_json())


@app.command()
def failures(
    stage: str | None = None,
    include_resolved: Annotated[
        bool, typer.Option(help="Also list inputs whose latest run succeeded")
    ] = False,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 100,
) -> None:
    """Print inputs whose latest run failed, with attempt counts, one JSON line each."""

    from ragforge.orchestration.history import RunHistory

    settings = get_settings()
    with traced("failures", settings):
        engine = make_engine(settings)
        try:
            found = RunHistory(engine).failures(
                stage=stage, include_resolved=include_resolved, limit=limit
            )
        finally:
            engine.dispose()
    for failure in found:
        typer.echo(failure.model_dump_json())


@app.command()
def retrieve(
    query: str,
    method: Annotated[str, typer.Option(help="bm25, vector, or hybrid")] = "hybrid",
    reranker: str | None = None,
    model: str | None = None,
    limit: Annotated[int, typer.Option(min=1, max=100)] = 10,
    chunking_fingerprint: str | None = None,
    document_id: Annotated[list[UUID] | None, typer.Option()] = None,
    record: Annotated[bool, typer.Option("--record/--no-record")] = True,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    correlation_id: UUID | None = None,
) -> None:
    """Search the current versions of active documents; prints ranked chunks."""
    settings = get_settings()
    with traced("retrieve", settings, correlation_id) as correlation:
        service = RetrievalService.from_settings(settings)
        try:
            request = RetrievalRequest(
                query=query,
                method=method,  # type: ignore[arg-type]
                reranker=reranker,
                model=model,
                limit=limit,
                chunking_fingerprint=chunking_fingerprint,
                filters={"document_ids": [str(d) for d in document_id]} if document_id else {},
            )
            result = service.retrieve(request, correlation_id=correlation, record=record)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            service.client.close()
            service.engine.dispose()
    if json_output:
        typer.echo(result.model_dump_json())
        return
    corpus = result.corpus
    typer.echo(
        f"{result.method}{'+' + result.reranker if result.reranker else ''}: "
        f"{len(result.hits)} hits from {corpus.chunk_sets} chunk sets "
        f"({corpus.lexical_chunk_sets} lexical, {corpus.vector_chunk_sets} vector) "
        f"in {result.duration_seconds * 1000:.1f} ms; run {result.retrieval_run_id}"
    )
    for hit in result.hits:
        snippet = " ".join(hit.text.split())[:100]
        typer.echo(f"{hit.rank:>3}. {hit.score:.4f}  {hit.title} | {snippet}")


@app.command()
def lineage(
    identifier: Annotated[UUID, typer.Argument(help="A retrieval run ID, or a chunk ID")],
    rank: Annotated[int, typer.Option(min=1, help="Which hit of the retrieval run")] = 1,
    chunk_id: Annotated[bool, typer.Option("--chunk", help="The ID names a chunk")] = False,
    verify: Annotated[
        bool, typer.Option("--verify", help="Prove each step from the stored bytes")
    ] = False,
) -> None:
    """Trace a retrieval hit back to its original bytes and everything that transformed them.

    Prints the path as JSON. With --verify, exits 1 when a step contradicts its record.
    """

    from ragforge.orchestration.lineage import LineageService
    from ragforge.orchestration.pipeline import Services

    settings = get_settings()
    with traced("lineage", settings):
        services = Services.from_settings(settings)
        try:
            service = LineageService(services)
            found = (
                service.trace_chunk(identifier, verify=verify)
                if chunk_id
                else service.trace_hit(identifier, rank, verify=verify)
            )
        except NotFoundError as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            services.close()
    typer.echo(found.model_dump_json())
    if verify and not found.verified:
        raise typer.Exit(1)


@app.command("rerankers")
def list_rerankers() -> None:
    """List rerankers that can be selected."""
    for info in default_rerankers(get_settings()).describe():
        typer.echo(info.model_dump_json())


@app.command("evaluate-retrieval")
def evaluate_retrieval(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("."),
    k: Annotated[int, typer.Option(min=1, max=100)] = 10,
    configuration: Annotated[
        list[str] | None,
        typer.Option(help="method or method+reranker, e.g. hybrid+proximity; repeatable"),
    ] = None,
    model: str | None = None,
    chunking_fingerprint: str | None = None,
    record: Annotated[bool, typer.Option("--record/--no-record")] = True,
    json_lines: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Score retrieval configurations on a labelled question set (JSON Lines).

    Document paths in the dataset are relative to ROOT. Without --configuration,
    bm25, vector, hybrid, and hybrid+proximity are compared.
    """
    from ragforge.evaluation.retrieval import (
        STANDARD_CONFIGURATIONS,
        RetrievalEvaluator,
        format_reports,
        load_dataset,
    )

    settings = get_settings()
    with traced("evaluate-retrieval", settings):
        service = RetrievalService.from_settings(settings)
        try:
            loaded = load_dataset(dataset, root)
            templates = list(STANDARD_CONFIGURATIONS)
            if configuration:
                templates = []
                for item in configuration:
                    method, _, reranker = item.partition("+")
                    templates.append(
                        RetrievalRequest(
                            query="-",
                            method=method,  # type: ignore[arg-type]
                            reranker=reranker or None,
                        )
                    )
            templates = [
                t.model_copy(
                    update={
                        "model": model if t.method != "bm25" else None,
                        "chunking_fingerprint": chunking_fingerprint,
                    }
                )
                for t in templates
            ]
            reports = RetrievalEvaluator(service).evaluate(loaded, templates, k, record=record)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            service.client.close()
            service.engine.dispose()
    if json_lines:
        for report in reports:
            typer.echo(report.model_dump_json(exclude={"results"}))
        return
    first = reports[0]
    typer.echo(
        f"{loaded.name}: {first.queries} questions, k={k}, corpus {first.corpus_sha256[:12]}"
        + (f", {len(first.unanswerable)} without relevant chunks" if first.unanswerable else "")
    )
    typer.echo(format_reports(reports))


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


def _require_streaming() -> None:
    from importlib.util import find_spec

    if find_spec("aiokafka") is None:
        typer.echo("error: this command needs the streaming extra (aiokafka)", err=True)
        raise typer.Exit(2)


@events_app.command("topics")
def create_topics() -> None:
    """Create missing topics and print every topic. The relay and consumers do this too."""

    _require_streaming()
    import asyncio

    from ragforge.events.broker import all_topics, ensure_topics, topic_name

    settings = get_settings()
    configure_logging(settings.log_level)
    created = set(asyncio.run(ensure_topics(settings)))
    for topic in all_topics():
        name = topic_name(settings, topic)
        typer.echo(f"{name}  {'created' if name in created else 'exists'}")


@events_app.command("relay")
def relay_events() -> None:
    """Publish the outbox until interrupted. Several may run; one publishes at a time."""

    _require_streaming()
    from ragforge.events.broker import run_relay, serve

    settings = get_settings()
    configure_logging(settings.log_level)
    if not settings.events_enabled:
        typer.echo("warning: RAGFORGE_EVENTS_ENABLED is false; nothing new is written", err=True)
    engine = make_engine(settings, instrument=False)
    try:
        serve(lambda stop: run_relay(engine, settings, stop))
    finally:
        engine.dispose()


@events_app.command("work")
def consume_events(
    stage: Annotated[
        list[str] | None,
        typer.Option(
            help="normalization, chunking, lexical_indexing, embedding, indexing "
            "(repeatable; default all)"
        ),
    ] = None,
) -> None:
    """Run stage consumers until interrupted, finishing the events in progress.

    Run more processes to scale: consumers of a stage share its topic's partitions.
    """

    _require_streaming()
    from ragforge.events.broker import run_workers, serve
    from ragforge.events.consumer import CONSUMERS, EventProcessor
    from ragforge.orchestration.pipeline import Services

    unknown = set(stage or ()) - set(CONSUMERS)
    if unknown:
        typer.echo(f"error: unknown stages {', '.join(sorted(unknown))}", err=True)
        raise typer.Exit(2)
    settings = get_settings()
    # No command-wide trace: each event is handled in the trace of its own correlation ID.
    configure_logging(settings.log_level)
    configure_tracing(settings)
    services = Services.from_settings(settings)
    try:
        processors = [
            EventProcessor(services, settings, consumer)
            for consumer in CONSUMERS
            if consumer in set(stage or CONSUMERS)
        ]
        serve(lambda stop: run_workers(processors, settings, stop))
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    finally:
        services.close()


@events_app.command("status")
def event_status() -> None:
    """Print outbox, delivery, and dead-letter counts as JSON."""

    from ragforge.events.dead_letters import DeadLetterQueue

    settings = get_settings()
    with traced("events-status", settings):
        engine = make_engine(settings)
        try:
            found = DeadLetterQueue(engine).status()
        finally:
            engine.dispose()
    typer.echo(found.model_dump_json())


@events_app.command("dead-letters")
def list_dead_letters(
    dead_letter_status: Annotated[
        str, typer.Option("--status", help="open, replayed, discarded, or all")
    ] = "open",
    consumer: str | None = None,
    event_type: str | None = None,
    error_type: str | None = None,
    document_id: Annotated[UUID | None, typer.Option("--document")] = None,
    correlation_id: UUID | None = None,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 100,
) -> None:
    """Print dead letters with their failure context, one JSON line each, oldest first."""

    from ragforge.events.dead_letters import DeadLetterFilter, DeadLetterQueue

    if dead_letter_status not in ("open", "replayed", "discarded", "all"):
        typer.echo("error: --status is open, replayed, discarded, or all", err=True)
        raise typer.Exit(2)
    settings = get_settings()
    with traced("events-dead-letters", settings):
        engine = make_engine(settings)
        try:
            found = DeadLetterQueue(engine).list(
                DeadLetterFilter(
                    consumer=consumer,
                    event_type=event_type,
                    error_type=error_type,
                    document_id=document_id,
                    correlation_id=correlation_id,
                ),
                None if dead_letter_status == "all" else dead_letter_status,  # type: ignore[arg-type]
                limit,
            )
        finally:
            engine.dispose()
    for letter in found:
        typer.echo(letter.model_dump_json())


@events_app.command("replay")
def replay_dead_letters(
    dead_letter_ids: Annotated[list[UUID] | None, typer.Argument()] = None,
    consumer: str | None = None,
    event_type: str | None = None,
    error_type: str | None = None,
    document_id: Annotated[UUID | None, typer.Option("--document")] = None,
    every: Annotated[bool, typer.Option("--all", help="Every open dead letter")] = False,
    limit: Annotated[int, typer.Option(min=1, max=500)] = 100,
    note: str | None = None,
) -> None:
    """Replay dead letters by ID or by filter, to the consumer that failed them only.

    Prints the ID of each dead letter replayed. Unreadable messages cannot be replayed.
    """

    from ragforge.events.dead_letters import DeadLetterFilter, DeadLetterQueue

    where = DeadLetterFilter(
        consumer=consumer, event_type=event_type, error_type=error_type, document_id=document_id
    )
    filtered = where != DeadLetterFilter()
    if sum((bool(dead_letter_ids), filtered, every)) != 1:
        typer.echo("error: give dead-letter IDs, or filters, or --all", err=True)
        raise typer.Exit(2)
    settings = get_settings()
    with traced("events-replay", settings):
        engine = make_engine(settings)
        try:
            queue = DeadLetterQueue(engine)
            if dead_letter_ids:
                replayed = [queue.replay(item, note).dead_letter_id for item in dead_letter_ids]
            else:
                replayed = list(queue.replay_matching(where, limit, note))
        except (NotFoundError, ConflictError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            engine.dispose()
    for item in replayed:
        typer.echo(str(item))


@events_app.command("discard")
def discard_dead_letter(
    dead_letter_id: UUID, note: Annotated[str, typer.Option(help="Why it needs no replay")]
) -> None:
    """Close one dead letter without replaying it. The record and the note are kept."""

    from ragforge.events.dead_letters import DeadLetterQueue

    settings = get_settings()
    with traced("events-discard", settings):
        engine = make_engine(settings)
        try:
            found = DeadLetterQueue(engine).discard(dead_letter_id, note)
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            engine.dispose()
    typer.echo(found.model_dump_json())


@contextmanager
def _migrations(
    command: str, correlation_id: UUID | None = None
) -> Iterator[tuple["ModelMigrations", UUID]]:
    """Run one models command as one trace; a refused request exits with 2."""

    from ragforge.orchestration.model_migration import ModelMigrations
    from ragforge.orchestration.pipeline import Services

    settings = get_settings()
    with traced(f"models-{command}", settings, correlation_id) as correlation:
        services = Services.from_settings(settings)
        try:
            retrieval = RetrievalService(services.engine, services.indexing.client, settings)
            yield ModelMigrations(services, retrieval), correlation
        except (NotFoundError, ConflictError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            services.close()


@models_app.command("list")
def list_models() -> None:
    """Print every known model with its index coverage, the serving one first."""

    with _migrations("list") as (migrations, _):
        found = migrations.models()
    for model in found:
        typer.echo(model.model_dump_json())


@models_app.command("migrate")
def migrate_model(
    candidate: Annotated[str, typer.Argument(help="name or name@version")],
    note: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Open a migration from the serving model to CANDIDATE. `build` then embeds the corpus."""

    with _migrations("migrate", correlation_id) as (migrations, correlation):
        found = migrations.start(candidate, note, correlation)
    typer.echo(found.model_dump_json())


@models_app.command("migrations")
def list_migrations(limit: Annotated[int, typer.Option(min=1, max=500)] = 20) -> None:
    """Print the latest migrations, one JSON line each, newest first."""

    with _migrations("migrations") as (migrations, _):
        found = migrations.migrations(limit)
    for migration in found:
        typer.echo(migration.model_dump_json(exclude={"reports", "transitions"}))


@models_app.command("show")
def show_migration(migration_id: UUID) -> None:
    """Print one migration with its reports, its transitions, and both models' coverage."""

    with _migrations("show") as (migrations, _):
        found = migrations.migration(migration_id).model_dump(mode="json")
        coverage = migrations.coverage(migration_id)
    typer.echo(
        _json(found | {"coverage": {role: item.model_dump() for role, item in coverage.items()}})
    )


@models_app.command("build")
def build_candidate(
    migration: Annotated[UUID | None, typer.Option(help="Default: the open migration")] = None,
    document: Annotated[
        list[UUID] | None, typer.Option(help="Only this document (repeatable), as a trial")
    ] = None,
    limit: Annotated[int | None, typer.Option(min=1, help="At most this many documents")] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Embed and index the corpus with the candidate, in a collection of its own.

    Continues where an earlier build stopped. Exits 1 when a document failed.
    """

    with _migrations("build", correlation_id) as (migrations, correlation):
        report = migrations.build(
            migration or migrations.open_migration(),
            documents=document,
            limit=limit,
            correlation_id=correlation,
        )
    typer.echo(report.model_dump_json())
    if report.failures:
        raise typer.Exit(1)


@models_app.command("evaluate")
def evaluate_candidate(
    dataset: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("."),
    k: Annotated[int, typer.Option(min=1, max=100)] = 10,
    max_regression: Annotated[
        float, typer.Option(min=0, max=1, help="Loss of recall@K or nDCG@K that still passes")
    ] = 0.02,
    migration: Annotated[UUID | None, typer.Option(help="Default: the open migration")] = None,
    json_output: Annotated[bool, typer.Option("--json")] = False,
    correlation_id: UUID | None = None,
) -> None:
    """Compare the candidate with the incumbent on a labelled question set, and store it.

    Exits 1 when the candidate lost more than --max-regression in any configuration.
    """

    from ragforge.evaluation.retrieval import load_dataset
    from ragforge.orchestration.model_migration import format_report

    with _migrations("evaluate", correlation_id) as (migrations, correlation):
        report = migrations.evaluate(
            migration or migrations.open_migration(),
            load_dataset(dataset, root),
            k=k,
            max_regression=max_regression,
            correlation_id=correlation,
        )
    typer.echo(report.model_dump_json() if json_output else format_report(report))
    if not report.passed:
        raise typer.Exit(1)


def _echo_change(change: "ServingChange") -> None:
    """The switch has happened, so what its index still lacks is a warning, not an error."""

    typer.echo(change.model_dump_json())
    lacking = change.catch_up.coverage.pending
    if lacking:
        typer.echo(
            f"warning: {lacking} documents are not indexed with {change.serving_model}; "
            "run `ragforge backfill --all`",
            err=True,
        )
    if change.missing_points != 0:
        typer.echo(
            f"warning: the index of {change.serving_model} is incomplete or did not answer; "
            "run `ragforge reconcile --check vectors --repair`",
            err=True,
        )


@models_app.command("promote")
def promote_candidate(
    migration: Annotated[UUID | None, typer.Option(help="Default: the open migration")] = None,
    accept_quarantined: Annotated[
        bool, typer.Option(help="Accept documents whose text the candidate rejects")
    ] = False,
    note: str | None = None,
    correlation_id: UUID | None = None,
) -> None:
    """Serve the candidate from now on. Refused without a stored report that passed."""

    with _migrations("promote", correlation_id) as (migrations, correlation):
        change = migrations.promote(
            migration or migrations.open_migration(),
            note,
            accept_quarantined=accept_quarantined,
            correlation_id=correlation,
        )
    _echo_change(change)


@models_app.command("rollback")
def rollback_model(
    note: Annotated[str, typer.Option(help="Why the model is rolled back")],
    migration: Annotated[UUID | None, typer.Option(help="Default: the latest promotion")] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Serve the previous model again at once, then index what it missed meanwhile."""

    with _migrations("rollback", correlation_id) as (migrations, correlation):
        change = migrations.rollback(
            migration or migrations.latest_promotion(), note, correlation_id=correlation
        )
    _echo_change(change)


@models_app.command("cancel")
def cancel_migration(
    note: Annotated[str, typer.Option(help="Why the migration is given up")],
    migration: Annotated[UUID | None, typer.Option(help="Default: the open migration")] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Give an open migration up. The vectors built so far stay and can be reused."""

    with _migrations("cancel", correlation_id) as (migrations, correlation):
        found = migrations.cancel(
            migration or migrations.open_migration(), note, correlation_id=correlation
        )
    typer.echo(found.model_dump_json())


@contextmanager
def _lakehouse(
    command: str, correlation_id: UUID | None = None
) -> Iterator[tuple["Lakehouse", UUID]]:
    """Run one lakehouse command as one trace.

    Exits with 2 for an error that repeating the command cannot fix, and with 1 when storage
    did not answer or another command holds the writer lock.
    """

    from importlib.util import find_spec

    if find_spec("pyiceberg") is None:
        typer.echo("error: this command needs the lakehouse extra (pyiceberg)", err=True)
        raise typer.Exit(2)
    from sqlalchemy.exc import OperationalError

    from ragforge.lakehouse.errors import LakehouseUnavailableError
    from ragforge.lakehouse.store import Lakehouse

    settings = get_settings()
    with traced(f"lakehouse-{command}", settings, correlation_id) as correlation:
        lakehouse = Lakehouse.from_settings(settings)
        try:
            yield lakehouse, correlation
        except (ArtifactIntegrityError, ConflictError, NotFoundError, ValueError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        except (LakehouseUnavailableError, OperationalError) as error:
            reason = (
                "PostgreSQL did not answer, or another lakehouse command is running"
                if isinstance(error, OperationalError)
                else str(error)
            )
            typer.echo(f"error: {reason}; run the command again", err=True)
            raise typer.Exit(1) from error
        finally:
            lakehouse.engine.dispose()


def _json(value: Any) -> str:
    return orjson.dumps(value, default=str).decode()


@lakehouse_app.command("sync")
def lakehouse_sync(correlation_id: UUID | None = None) -> None:
    """Export what PostgreSQL has and the lakehouse lacks, then pin new evaluations.

    A repeated sync does nothing. Prints the report and the pins made as one JSON line.
    """

    with _lakehouse("sync", correlation_id) as (lakehouse, correlation):
        from ragforge.lakehouse.corpora import EvaluationCorpora
        from ragforge.lakehouse.sync import LakehouseSync

        report = LakehouseSync(lakehouse).sync(correlation)
        pins = EvaluationCorpora(lakehouse).pin_pending()
    typer.echo(
        _json(report.model_dump(mode="json") | {"pins": [p.model_dump(mode="json") for p in pins]})
    )


@lakehouse_app.command("status")
def lakehouse_status() -> None:
    """Print the latest commit, records not exported yet, and rows behind the schema."""

    with _lakehouse("status") as (lakehouse, _):
        from ragforge.lakehouse.evolution import LakehouseEvolution
        from ragforge.lakehouse.ledger import pending_counts

        head = lakehouse.head()
        with lakehouse.engine.connect() as connection:
            pending = pending_counts(connection)
        found = {
            "head": head.model_dump(mode="json") if head else None,
            "pending_records": pending,
            "tables_to_evolve": [
                name
                for name, definition in lakehouse.definitions.items()
                if head and head.tables[name].schema_version < definition.version
            ],
            "rows_to_backfill": LakehouseEvolution(lakehouse).outdated_rows() if head else {},
        }
    typer.echo(_json(found))


@lakehouse_app.command("commits")
def lakehouse_commits(limit: Annotated[int, typer.Option(min=1, max=1000)] = 20) -> None:
    """Print the latest commits, one JSON line each, newest first."""

    with _lakehouse("commits") as (lakehouse, _):
        found = lakehouse.commits(limit)
    for commit in found:
        typer.echo(commit.model_dump_json())


@lakehouse_app.command("evolve")
def lakehouse_evolve(correlation_id: UUID | None = None) -> None:
    """Bring every table to the current schema. Changes metadata only; rewrites no data."""

    with _lakehouse("evolve", correlation_id) as (lakehouse, correlation):
        from ragforge.lakehouse.evolution import LakehouseEvolution

        report = LakehouseEvolution(lakehouse).evolve(correlation)
    typer.echo(report.model_dump_json())


@lakehouse_app.command("backfill")
def lakehouse_backfill(
    table: Annotated[
        list[str] | None, typer.Option(help="History table to backfill (repeatable; default all)")
    ] = None,
    max_partitions: Annotated[int | None, typer.Option(min=1)] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Fill columns added by an evolution in rows written before it, one partition at a time.

    Every partition is committed on its own, so a stopped backfill continues where it was.
    """

    with _lakehouse("backfill", correlation_id) as (lakehouse, correlation):
        from ragforge.lakehouse.evolution import LakehouseEvolution

        report = LakehouseEvolution(lakehouse).backfill(table, max_partitions, correlation)
    typer.echo(report.model_dump_json())


@lakehouse_app.command("maintain")
def lakehouse_maintain(
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Report only")] = False,
    correlation_id: UUID | None = None,
) -> None:
    """Compact small files, expire old commits, and delete files nothing refers to.

    Commits that a recorded evaluation needs are kept until `release`.
    """

    with _lakehouse("maintain", correlation_id) as (lakehouse, correlation):
        from ragforge.lakehouse.maintenance import LakehouseMaintenance

        report = LakehouseMaintenance(lakehouse).maintain(dry_run, correlation)
    typer.echo(report.model_dump_json())


@lakehouse_app.command("validate")
def lakehouse_validate(
    commit: Annotated[int | None, typer.Option(help="Commit ID (default the latest)")] = None,
    path: Annotated[Path | None, typer.Option(help="DuckDB file to write")] = None,
    correlation_id: UUID | None = None,
) -> None:
    """Load a commit into DuckDB, build the dbt models, and run every data test.

    The DuckDB file stays for queries. Failed checks print the report and exit with 1.
    """

    with _lakehouse("validate", correlation_id) as (lakehouse, correlation):
        from ragforge.lakehouse.validation import LakehouseChecksFailedError, LakehouseValidator

        chosen = lakehouse.commit(commit) if commit is not None else None
        try:
            report = LakehouseValidator(lakehouse).validate(chosen, path, correlation)
        except LakehouseChecksFailedError as error:
            typer.echo(error.report.model_dump_json())
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(1) from error
    typer.echo(report.model_dump_json())


@lakehouse_app.command("query")
def lakehouse_query(
    sql: str,
    commit: Annotated[int | None, typer.Option(help="Commit ID (default the latest)")] = None,
    as_of: Annotated[
        str | None, typer.Option(help="ISO 8601 time; UTC when it names no offset")
    ] = None,
    evaluation: Annotated[UUID | None, typer.Option(help="Corpus of this evaluation run")] = None,
) -> None:
    """Run one SELECT over the lakehouse as of a commit, one JSON line per row."""

    if sum(option is not None for option in (commit, as_of, evaluation)) > 1:
        typer.echo("error: give one of --commit, --as-of, and --evaluation", err=True)
        raise typer.Exit(2)
    with _lakehouse("query") as (lakehouse, _):
        from ragforge.lakehouse.corpora import EvaluationCorpora
        from ragforge.lakehouse.query import query

        if commit is not None:
            chosen = lakehouse.commit(commit)
        elif as_of is not None:
            moment = datetime.fromisoformat(as_of)
            chosen = lakehouse.commit_as_of(moment if moment.tzinfo else moment.replace(tzinfo=UTC))
        elif evaluation is not None:
            chosen = EvaluationCorpora(lakehouse).commit_of(evaluation)
        else:
            head = lakehouse.head()
            if head is None:
                raise ConflictError("the lakehouse is empty; run `ragforge lakehouse sync`")
            chosen = head
        rows = query(lakehouse, sql, chosen)
    for row in rows.to_pylist():
        typer.echo(_json(row))


@lakehouse_app.command("pins")
def lakehouse_pins() -> None:
    """Print which commit reproduces the corpus of each recorded evaluation."""

    with _lakehouse("pins") as (lakehouse, _):
        from ragforge.lakehouse.corpora import EvaluationCorpora

        found = EvaluationCorpora(lakehouse).pins()
    for pin in found:
        typer.echo(pin.model_dump_json())


@lakehouse_app.command("corpus")
def lakehouse_corpus(
    evaluation_run_id: UUID,
    output: Annotated[Path | None, typer.Option(help="Write its chunks as JSON Lines")] = None,
) -> None:
    """Reproduce the corpus an evaluation measured, and prove it by its recorded digest."""

    with _lakehouse("corpus") as (lakehouse, _):
        from ragforge.lakehouse.corpora import EvaluationCorpora

        corpora = EvaluationCorpora(lakehouse)
        if output is None:
            found = corpora.reproduce(evaluation_run_id)
        else:
            found = corpora.export(evaluation_run_id, output)
    typer.echo(found.model_dump_json())


@lakehouse_app.command("release")
def lakehouse_release(
    evaluation_run_id: UUID,
    note: Annotated[str, typer.Option(help="Why its corpus is no longer needed")],
) -> None:
    """Let retention expire the corpus of an evaluation. It cannot be reproduced afterwards."""

    with _lakehouse("release") as (lakehouse, _):
        from ragforge.lakehouse.corpora import EvaluationCorpora

        pin = EvaluationCorpora(lakehouse).release(evaluation_run_id, note)
    typer.echo(pin.model_dump_json())


@demo_app.command("corpus")
def demo_corpus(
    directory: Path,
    documents: Annotated[int, typer.Option(min=1, max=1_000_000)] = 200,
    seed: int = 7,
) -> None:
    """Generate a corpus in an empty directory: documents, questions, and a manifest.

    The same seed and size give the same bytes on every machine.
    """
    from ragforge.demo.corpus import generate

    try:
        manifest = generate(directory, documents, seed)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    typer.echo(manifest.model_dump_json(exclude={"files"}))


@demo_app.command("revise")
def demo_revise(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    share: Annotated[float, typer.Option(min=0, max=1)] = 0.02,
) -> None:
    """Change a share of a generated corpus, reproducibly. Prints the changed files."""
    from ragforge.demo.corpus import revise

    try:
        changed = revise(directory, share)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    for path in changed:
        typer.echo(str(path))


@demo_app.command("load")
def demo_load(
    url: Annotated[str, typer.Option(help="Base URL of a running API")] = "http://localhost:8000",
    upload: Annotated[
        list[Path] | None,
        typer.Option(exists=True, help="Upload these files or directories first (repeatable)"),
    ] = None,
    questions: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Retrieval dataset to query with"),
    ] = None,
    requests: Annotated[int, typer.Option(min=1, max=1_000_000)] = 200,
    concurrency: Annotated[int, typer.Option(min=1, max=256)] = 4,
    method: str = "hybrid",
) -> None:
    """Send uploads or queries to a running API from concurrent clients.

    Prints one JSON report per load: throughput, latency percentiles, and errors by kind.
    Exits 1 when a request failed. Uploads are ingested and queries are recorded by the
    target like any others.
    """
    from functools import partial

    from ragforge.demo.load import HttpTarget, read_questions, run_load
    from ragforge.evaluation.chunking import corpus_files

    if not upload and questions is None:
        typer.echo("error: give --upload, --questions, or both", err=True)
        raise typer.Exit(2)
    target = HttpTarget(url, concurrency)
    reports = []
    try:
        if upload:
            uploads = [partial(target.upload, path) for path in corpus_files(upload)]
            reports.append(run_load("uploads", uploads, concurrency)[0])
        if questions is not None:
            asked = read_questions(questions)
            queries = [
                partial(target.retrieve, asked[number % len(asked)], method)
                for number in range(requests)
            ]
            reports.append(run_load(f"{method} queries", queries, concurrency)[0])
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    for report in reports:
        typer.echo(report.model_dump_json())
    if any(report.failed for report in reports):
        raise typer.Exit(1)


@demo_app.command("run")
def demo_run(
    output: Annotated[
        Path | None, typer.Option(help="Empty directory for the report; default data/demo/<time>")
    ] = None,
    documents: Annotated[int, typer.Option(min=50, max=1_000_000)] = 200,
    seed: int = 7,
    concurrency: Annotated[int, typer.Option(min=1, max=10)] = 4,
    queries: Annotated[int, typer.Option(min=1, max=1_000_000)] = 200,
    streaming: Annotated[
        bool, typer.Option(help="Demonstrate the outage on the broker, when one answers")
    ] = True,
    keep: Annotated[bool, typer.Option("--keep", help="Keep the sandbox to look around")] = False,
) -> None:
    """Run the showcase: ingest, change, migrate, break, recover, and prove each claim.

    It works in a PostgreSQL schema, buckets, collections, and topics of its own on the
    configured servers and removes them afterwards; nothing else is written. Writes
    showcase.md, showcase.json, and the workers' logs. Exits 1 when a check failed.
    """
    from ragforge.demo.report import markdown
    from ragforge.demo.sandbox import Sandbox
    from ragforge.demo.showcase import Showcase

    output = output or Path("data/demo") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if output.exists() and any(output.iterdir()):
        typer.echo(f"error: {output} is not empty", err=True)
        raise typer.Exit(2)
    # The story is told by the showcase itself; the workers' logs are kept in files.
    settings = get_settings().model_copy(update={"log_level": "ERROR"})
    sandbox = Sandbox(settings)
    with traced("demo-run", settings):
        try:
            sandbox.create()
            showcase = Showcase(
                sandbox,
                output,
                documents=documents,
                seed=seed,
                concurrency=concurrency,
                queries=queries,
                streaming=streaming,
                say=typer.echo,
            )
            try:
                report = showcase.run()
            finally:
                showcase.close()
        except (ValueError, RuntimeError) as error:
            typer.echo(f"error: {error}", err=True)
            raise typer.Exit(2) from error
        finally:
            if keep:
                typer.echo(f"kept; delete it with: ragforge demo remove {sandbox.name}")
            else:
                for problem in sandbox.remove():
                    typer.echo(f"warning: could not delete {sandbox.name} {problem}", err=True)
    (output / "showcase.md").write_text(markdown(report), "utf-8", newline="\n")
    (output / "showcase.json").write_text(report.model_dump_json(indent=2), "utf-8")
    typer.echo(f"{'passed' if report.passed else 'FAILED'}: see {output / 'showcase.md'}")
    if not report.passed:
        raise typer.Exit(1)


@demo_app.command("remove")
def demo_remove(name: Annotated[str, typer.Argument(help="demo_<12 hex digits>")]) -> None:
    """Delete a sandbox that `demo run --keep` or an interrupted run left behind."""
    from ragforge.demo.sandbox import Sandbox

    try:
        sandbox = Sandbox(get_settings(), name)
    except ValueError as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(2) from error
    problems = sandbox.remove()
    for problem in problems:
        typer.echo(f"error: could not delete {name} {problem}", err=True)
    if problems:
        raise typer.Exit(1)
    typer.echo(f"deleted {name}")


if __name__ == "__main__":
    app()
