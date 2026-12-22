"""Reads control-plane records as rows of the lakehouse tables.

Every function takes a connection from `snapshot`, so one lakehouse commit describes one
moment. The transaction is read-only: PostgreSQL itself refuses a write from an export.

Functions of state tables return the whole table; functions of history tables return the rows
of the given records. All return exactly `TableDefinition.arrow_schema()`.
"""

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from typing import Any
from uuid import UUID

import orjson
import pyarrow as pa
from sqlalchemy import Connection, Engine, text

from ragforge.domain.contracts import NormalizedDocument
from ragforge.lakehouse.tables import TABLES, TableDefinition, count_words

_DEFINITIONS = {table.name: table for table in TABLES}
FETCH_ROWS = 10_000

ReadArtifact = Callable[[str, str, int], bytes]
"""Reads a Silver artifact by (URI, SHA-256, size) and proves that it is the recorded one."""


@contextmanager
def snapshot(engine: Engine) -> Iterator[tuple[Connection, datetime]]:
    """One read-only, repeatable-read view of the control plane, and the time it shows."""

    with (
        engine.connect().execution_options(
            isolation_level="REPEATABLE READ", postgresql_readonly=True
        ) as connection,
        connection.begin(),
    ):
        moment = connection.scalar(text("SELECT now()"))
        assert isinstance(moment, datetime)
        yield connection, moment


def _table(
    definition: TableDefinition, rows: Iterator[Mapping[str, Any]] | list[dict[str, Any]]
) -> pa.Table:
    schema = definition.arrow_schema()
    batches: list[pa.RecordBatch] = []
    page: list[Mapping[str, Any]] = []
    for row in rows:
        page.append(row)
        if len(page) == FETCH_ROWS:
            batches.append(pa.RecordBatch.from_pylist(page, schema=schema))
            page = []
    if page:
        batches.append(pa.RecordBatch.from_pylist(page, schema=schema))
    return pa.Table.from_batches(batches, schema=schema)


def _query(connection: Connection, name: str, sql: str, **parameters: Any) -> pa.Table:
    """Rows of `sql`, whose columns are named after the table's columns."""

    result = connection.execute(text(sql), parameters)
    return _table(_DEFINITIONS[name], (dict(row) for row in result.mappings()))


def content_digest(definition: TableDefinition, rows: pa.Table) -> str:
    """Digest of a state table's rows and schema version, whatever order the rows are in.

    An equal digest means the table already holds these rows, so a sync leaves it alone.
    """

    ordered = rows.sort_by([(name, "ascending") for name in definition.key])
    digest = hashlib.sha256(f"{definition.name}:{definition.version}\n".encode())
    for batch in ordered.to_batches(max_chunksize=FETCH_ROWS):
        for row in batch.to_pylist():
            digest.update(orjson.dumps(row, option=orjson.OPT_SORT_KEYS))
            digest.update(b"\n")
    return digest.hexdigest()


# State tables -----------------------------------------------------------------------------


def documents(connection: Connection) -> pa.Table:
    return _query(
        connection,
        "documents",
        "SELECT CAST(d.document_id AS text) AS document_id, d.source, d.source_uri, "
        "d.lifecycle_state, CAST(d.current_version_id AS text) AS current_version_id, "
        "v.content_sha256, v.mime_type, v.size_bytes, d.created_at, d.updated_at "
        "FROM documents d LEFT JOIN document_versions v ON v.version_id = d.current_version_id",
    )


def corpus_sets(connection: Connection) -> pa.Table:
    return _query(
        connection,
        "corpus_sets",
        "SELECT CAST(s.chunk_set_id AS text) AS chunk_set_id, "
        "CAST(s.normalization_id AS text) AS normalization_id, "
        "CAST(s.document_id AS text) AS document_id, CAST(s.version_id AS text) AS version_id, "
        "s.fingerprint AS chunking_fingerprint, n.created_at AS normalized_at, s.chunk_count, "
        "s.token_count, s.chunks_sha256, s.created_at, "
        "ARRAY(SELECT i.analyzer FROM lexical_index_sets i "
        "WHERE i.chunk_set_id = s.chunk_set_id "
        'ORDER BY i.analyzer COLLATE "C") AS lexical_analyzers, '
        "ARRAY(SELECT DISTINCT CAST(e.model_id AS text) AS model FROM embedding_sets e "
        "WHERE e.chunk_set_id = s.chunk_set_id ORDER BY model) AS embedding_model_ids "
        "FROM chunk_sets s "
        "JOIN normalized_documents n ON n.normalization_id = s.normalization_id",
    )


# History tables ---------------------------------------------------------------------------


def normalized_documents(
    connection: Connection, normalizations: Sequence[UUID], read: ReadArtifact
) -> pa.Table:
    """Silver artifacts with their text, which only the artifact holds."""

    rows: list[dict[str, Any]] = []
    for row in connection.execute(
        text(
            "SELECT normalization_id, document_id, version_id, run_id, parser_version, "
            "schema_version, fingerprint, title, language, metadata, char_count, text_sha256, "
            "storage_uri, artifact_sha256, artifact_bytes, created_at "
            "FROM normalized_documents WHERE normalization_id = ANY(:ids)"
        ),
        {"ids": list(normalizations)},
    ).mappings():
        artifact = NormalizedDocument.model_validate_json(
            read(row["storage_uri"], row["artifact_sha256"], row["artifact_bytes"])
        )
        rows.append(
            {
                "normalization_id": str(row["normalization_id"]),
                "document_id": str(row["document_id"]),
                "version_id": str(row["version_id"]),
                "run_id": str(row["run_id"]),
                "parser_version": row["parser_version"],
                "silver_schema_version": row["schema_version"],
                "fingerprint": row["fingerprint"],
                "title": row["title"],
                "language": row["language"],
                "metadata": _json(row["metadata"]),
                "text": artifact.text,
                "char_count": row["char_count"],
                "text_sha256": row["text_sha256"],
                "artifact_uri": row["storage_uri"],
                "artifact_sha256": row["artifact_sha256"],
                "artifact_bytes": row["artifact_bytes"],
                "created_at": row["created_at"],
                "word_count": count_words(artifact.text),
            }
        )
    return _table(_DEFINITIONS["normalized_documents"], rows)


def chunks(connection: Connection, chunk_sets: Sequence[UUID]) -> pa.Table:
    return _query(
        connection,
        "chunks",
        "SELECT CAST(c.chunk_id AS text) AS chunk_id, "
        "CAST(c.chunk_set_id AS text) AS chunk_set_id, "
        "CAST(s.normalization_id AS text) AS normalization_id, "
        "CAST(c.document_id AS text) AS document_id, CAST(c.version_id AS text) AS version_id, "
        "s.fingerprint AS chunking_fingerprint, c.chunk_index, c.text, c.text_sha256, "
        "c.token_count, c.start_offset, c.end_offset, s.created_at "
        "FROM chunks c JOIN chunk_sets s ON s.chunk_set_id = c.chunk_set_id "
        "WHERE c.chunk_set_id = ANY(:ids)",
        ids=list(chunk_sets),
    )


def embeddings(connection: Connection, embedding_sets: Sequence[UUID]) -> pa.Table:
    return _query(
        connection,
        "embeddings",
        "SELECT CAST(e.embedding_set_id AS text) AS embedding_set_id, "
        "CAST(e.chunk_set_id AS text) AS chunk_set_id, CAST(c.chunk_id AS text) AS chunk_id, "
        "CAST(e.document_id AS text) AS document_id, CAST(e.version_id AS text) AS version_id, "
        "c.chunk_index, c.text_sha256, CAST(e.model_id AS text) AS model_id, m.model, "
        "v.dimension, e.fingerprint AS embedding_fingerprint, v.vector_sha256, "
        "v.norm AS vector_norm, CAST(e.run_id AS text) AS run_id, e.created_at "
        "FROM embedding_sets e JOIN embedding_models m ON m.model_id = e.model_id "
        "JOIN chunks c ON c.chunk_set_id = e.chunk_set_id "
        "JOIN embedding_vectors v ON v.model_id = e.model_id AND v.text_sha256 = c.text_sha256 "
        "WHERE e.embedding_set_id = ANY(:ids)",
        ids=list(embedding_sets),
    )


def pipeline_facts(connection: Connection, runs: Sequence[UUID]) -> pa.Table:
    return _query(
        connection,
        "pipeline_facts",
        "SELECT CAST(r.run_id AS text) AS run_id, "
        "CAST(r.correlation_id AS text) AS correlation_id, "
        "COALESCE(r.stage, a.stage, 'unknown') AS stage, "
        "CAST(r.document_id AS text) AS document_id, r.input_type, r.input_id, "
        "r.status AS run_status, r.started_at AS run_started_at, "
        "r.finished_at AS run_finished_at, "
        "CAST(count(a.attempt_id) OVER (PARTITION BY r.run_id) AS integer) AS attempt_count, "
        "CAST(a.attempt_id AS text) AS attempt_id, "
        "COALESCE(a.attempt_number, 0) AS attempt_number, a.status AS attempt_status, a.outcome, "
        "a.duration_seconds, a.byte_count, a.error_type, "
        "COALESCE(a.started_at, r.started_at) AS started_at "
        "FROM pipeline_runs r LEFT JOIN stage_attempts a ON a.run_id = r.run_id "
        "WHERE r.run_id = ANY(:ids)",
        ids=list(runs),
    )


def evaluation_results(connection: Connection, evaluations: Sequence[UUID]) -> pa.Table:
    rows: list[dict[str, Any]] = []
    for row in connection.execute(
        text(
            "SELECT e.evaluation_run_id, e.dataset, e.dataset_sha256, e.fingerprint, c.method, "
            "c.reranker, c.configuration, e.corpus_sha256, e.k, e.query_count, e.metrics, "
            "e.results, e.created_at FROM evaluation_runs e "
            "JOIN retrieval_configurations c ON c.fingerprint = e.fingerprint "
            "WHERE e.evaluation_run_id = ANY(:ids)"
        ),
        {"ids": list(evaluations)},
    ).mappings():
        for result in row["results"]:
            rows.append(
                {
                    "evaluation_run_id": str(row["evaluation_run_id"]),
                    "dataset": row["dataset"],
                    "dataset_sha256": row["dataset_sha256"],
                    "configuration_fingerprint": row["fingerprint"],
                    "method": row["method"],
                    "reranker": row["reranker"],
                    "model": row["configuration"].get("model"),
                    "configuration": _json(row["configuration"]),
                    "corpus_sha256": row["corpus_sha256"],
                    "k": row["k"],
                    "query_count": row["query_count"],
                    "unanswerable": int(row["metrics"].get("unanswerable", 0)),
                    "example_id": result["example_id"],
                    "relevant_chunks": result["relevant_chunks"],
                    "relevant_ranks": result["relevant_ranks"],
                    **{name: result["metrics"][name] for name in _METRICS},
                    "evaluated_at": row["created_at"],
                }
            )
    return _table(_DEFINITIONS["evaluation_results"], rows)


_METRICS = ("recall", "precision", "mrr", "ndcg", "document_recall", "document_mrr")


def _json(value: Any) -> str:
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode()
