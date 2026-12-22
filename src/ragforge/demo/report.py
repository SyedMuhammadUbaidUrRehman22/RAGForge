"""The showcase's report as Markdown."""

from collections.abc import Iterable, Sequence

from ragforge.demo.load import LoadReport
from ragforge.demo.showcase import ShowcaseReport


def _table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines] + [""]


def _load(report: LoadReport) -> list[object]:
    latency = report.latency_ms
    measured = [latency.p50, latency.p95, latency.p99] if latency else []
    return [
        report.name,
        report.succeeded,
        report.failed,
        f"{report.seconds:.1f}",
        f"{report.per_second:.1f}",
        *(f"{value:.0f}" for value in measured),
        *([""] * (3 - len(measured))),
    ]


def markdown(report: ShowcaseReport) -> str:
    ingest, change, migration = report.ingest, report.change, report.migration
    lines = [
        "# RAGForge showcase",
        "",
        f"{'Every check passed' if report.passed else 'SOME CHECKS FAILED'} in "
        f"{report.seconds:.0f} seconds, {report.started_at:%Y-%m-%d %H:%M} UTC.",
        "",
        f"{report.documents} generated documents (seed {report.seed}, corpus "
        f"`{report.corpus_sha256[:12]}`), {report.concurrency} concurrent clients, "
        f"{report.machine}.",
        "",
        "## Claims and evidence",
        "",
        *_table(
            ("Claim", "Result", "Evidence"),
            ((c.claim, "pass" if c.ok else "**FAIL**", c.evidence) for c in report.checks),
        ),
        "## Unchanged work is skipped",
        "",
        *_table(
            ("", "First ingest", f"After {change.changed} changed"),
            (
                (label, getattr(ingest, name), getattr(change, name))
                for label, name in (
                    ("Documents changed", "changed"),
                    ("Documents unchanged", "unchanged"),
                    ("Stages run", "stages_run"),
                    ("Stages skipped", "stages_skipped"),
                    ("Vectors generated", "vectors_generated"),
                    ("Vectors reused", "vectors_reused"),
                )
            ),
        ),
        "## Throughput",
        "",
        *_table(
            ("Load", "Succeeded", "Failed", "Seconds", "Per second", "p50 ms", "p95 ms", "p99 ms"),
            (_load(item) for item in (ingest.load, change.load, *migration.queries.values())),
        ),
        f"The candidate's index was built at {migration.vectors_per_second:.0f} vectors per "
        f"second ({migration.vectors_generated} vectors in {migration.build_seconds:.1f} s, one "
        "document at a time).",
        "",
        "## Retrieval quality of the two models",
        "",
        f"{migration.report.query_count} questions, K = {migration.report.k}, report "
        f"`{migration.report.report_id}`.",
        "",
        *_table(
            ("Configuration", "Metric", "Incumbent", "Candidate", "Change"),
            (
                (
                    item.configuration,
                    metric,
                    f"{item.incumbent[metric]:.3f}",
                    f"{item.candidate[metric]:.3f}",
                    f"{item.candidate[metric] - item.incumbent[metric]:+.3f}",
                )
                for item in migration.report.comparisons
                for metric in ("recall", "mrr", "ndcg")
            ),
        ),
        "## Failure and recovery",
        "",
    ]
    if recovery := report.recovery:
        lines += _table(
            ("Step", "Evidence"),
            (
                ("Documents changed", recovery.changed),
                ("Embedding worker killed", f"process {recovery.killed_process}"),
                ("Retries", recovery.retries),
                ("Dead letters", recovery.dead_letters),
                ("Replayed", recovery.replayed),
                ("Embedded successfully", f"{recovery.finished_embeddings} (once each)"),
                ("From the change to searchable again", f"{recovery.seconds:.1f} s"),
            ),
        )
    else:
        lines += [f"Not demonstrated: {report.recovery_skipped}.", ""]
    found = report.reconciliation.found
    lines += [
        "Reconciliation then repaired "
        + ", ".join(f"{count} `{kind}`" for kind, count in sorted(found.items()))
        + f", and its next pass found {report.reconciliation.left}.",
        "",
        "## Lineage of one hit",
        "",
        *_table(("Step", "Recorded"), _steps(report)),
        "## Counts",
        "",
        *_table(
            ("", "Documents", "Versions", "Chunks", "Vectors", "Points", "Runs", "Failed runs"),
            (
                (
                    c.moment,
                    c.documents,
                    c.versions,
                    c.chunks,
                    c.vectors,
                    " + ".join(str(count) for count in c.points.values()),
                    c.runs_succeeded,
                    c.runs_failed,
                )
                for c in report.counts
            ),
        ),
        "Points are the incumbent's plus the candidate's collection.",
        "",
        "## Timeline",
        "",
        "```text",
        *(f"{e.seconds:7.1f} s  {e.phase:<9}  {e.message}" for e in report.timeline),
        "```",
    ]
    return "\n".join(lines) + "\n"


def _steps(report: ShowcaseReport) -> list[tuple[str, str]]:
    lineage = report.migration.example
    steps = []
    if hit := lineage.retrieval:
        steps.append(("Query", f"{hit.query} (rank {hit.rank}, run `{hit.retrieval_run_id}`)"))
    steps += [
        ("Embedding", f"{item.model}, set `{item.embedding_set_id}`") for item in lineage.embeddings
    ]
    chunk, silver, bronze = lineage.chunk, lineage.silver, lineage.bronze
    steps += [
        (
            "Chunk",
            f"{chunk.chunker_version}, number {chunk.chunk_index}, characters "
            f"{chunk.start_offset} to {chunk.end_offset}",
        ),
        ("Silver", f"{silver.parser_version}, SHA-256 `{silver.artifact_sha256[:16]}`"),
        (
            "Bronze",
            f"{bronze.size_bytes} bytes of {bronze.mime_type}, SHA-256 "
            f"`{bronze.content_sha256[:16]}`",
        ),
        ("Source", f"`{lineage.source.source_uri.rpartition('/')[2]}`"),
        *((f"Proof of {check.step}", check.detail) for check in lineage.checks or ()),
    ]
    return steps
