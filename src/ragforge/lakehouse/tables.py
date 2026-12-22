"""The Iceberg tables: columns, partitions, sort order, and schema evolution steps.

There are two kinds of table:

- A `state` table mirrors what PostgreSQL holds now. A sync replaces it whole when it
  changed, so an older snapshot shows an older state of the platform.
- A `history` table gains the rows of records that can no longer change, and keeps them after
  PostgreSQL deletes the record. Each row names the lakehouse commit that wrote it
  (`commit_id`) and the table's schema version at that time (`record_version`).

Policies that this module makes hard to break:

- Schema evolution is additive. An `Evolution` can only add optional columns and widen types,
  because it has no way to say anything else. Columns are never dropped, renamed, narrowed, or
  made required, so every old snapshot and every old reader keeps working. A step that adds
  columns can say how to derive them, which is what a backfill runs.
- A table is always created at version 1 and then evolved step by step, so a new deployment
  runs the same path as an old one.
- Partitions follow time, through hidden transforms: content tables by the month their
  records were created, pipeline facts by the day an attempt started. Small tables are not
  partitioned. IDs are random (UUIDv5), so partitioning by them would prune nothing.
- IDs and digests are strings. Iceberg has a UUID type, but engines differ in how they expose
  it, and these tables exist to be read by other engines.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import pyarrow as pa
from pyiceberg.partitioning import UNPARTITIONED_PARTITION_SPEC, PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.transforms import DayTransform, MonthTransform, Transform
from pyiceberg.types import (
    DoubleType,
    FloatType,
    IcebergType,
    IntegerType,
    ListType,
    LongType,
    NestedField,
    PrimitiveType,
    StringType,
    TimestamptzType,
)

COMMIT_COLUMN = "commit_id"
VERSION_COLUMN = "record_version"
WIDENINGS: frozenset[tuple[type[IcebergType], type[IcebergType]]] = frozenset(
    {(IntegerType, LongType), (FloatType, DoubleType)}
)
"""The type promotions Iceberg can apply without rewriting data."""

Derive = Callable[[pa.Table], Mapping[str, Any]]
"""Computes an evolution's new columns from rows that already have every older column.

Returns one Arrow array per added column, each as long as the input.
"""


@dataclass(frozen=True)
class Column:
    name: str
    type: IcebergType
    doc: str
    required: bool = True


@dataclass(frozen=True)
class Evolution:
    """One step from the previous schema version to the next. It can only add or widen."""

    reason: str
    add: tuple[Column, ...] = ()
    widen: Mapping[str, PrimitiveType] = field(default_factory=dict)
    derive: Derive | None = None

    def __post_init__(self) -> None:
        if not self.add and not self.widen:
            raise ValueError("an evolution must add or widen a column")
        if required := [column.name for column in self.add if column.required]:
            raise ValueError(f"evolution adds required columns: {', '.join(required)}")


@dataclass(frozen=True)
class TableDefinition:
    name: str
    kind: Literal["state", "history"]
    description: str
    key: tuple[str, ...]
    """The columns that identify a row."""
    columns: tuple[Column, ...]
    sort: tuple[str, ...]
    partition: tuple[str, Transform[Any, Any]] | None = None
    evolutions: tuple[Evolution, ...] = ()

    def __post_init__(self) -> None:
        known = {column.name: column.type for column in self.columns}
        for step in self.evolutions:
            for column in step.add:
                if column.name in known:
                    raise ValueError(f"{self.name}.{column.name} already exists")
                known[column.name] = column.type
            for name, wider in step.widen.items():
                if (type(known.get(name)), type(wider)) not in WIDENINGS:
                    raise ValueError(f"{self.name}.{name} cannot be widened to {wider}")
                known[name] = wider

    @property
    def version(self) -> int:
        """The schema version this code writes."""

        return 1 + len(self.evolutions)

    def at_version(self, version: int) -> "TableDefinition":
        """This table as it was defined at an earlier schema version."""

        if not 1 <= version <= self.version:
            raise ValueError(f"{self.name} has no schema version {version}")
        return TableDefinition(
            self.name,
            self.kind,
            self.description,
            self.key,
            self.columns,
            self.sort,
            self.partition,
            self.evolutions[: version - 1],
        )

    def current_columns(self) -> tuple[Column, ...]:
        """Every column at the current version, evolved ones last."""

        columns = list(self.columns)
        for step in self.evolutions:
            columns = [
                Column(c.name, step.widen.get(c.name, c.type), c.doc, c.required) for c in columns
            ]
            columns.extend(step.add)
        return tuple(columns)

    def schema(self) -> Schema:
        """The version 1 schema. The catalog assigns its own field IDs on creation."""

        return _schema(self.columns)

    def arrow_schema(self) -> pa.Schema:
        """The Arrow schema of rows a writer supplies: every current column but the stamps."""

        stamps = (COMMIT_COLUMN, VERSION_COLUMN)
        columns = tuple(c for c in self.current_columns() if c.name not in stamps)
        return pa.schema(
            [pa.field(f.name, f.type, f.nullable) for f in _schema(columns).as_arrow()]
        )

    def partition_spec(self) -> PartitionSpec:
        if self.partition is None:
            return UNPARTITIONED_PARTITION_SPEC
        column, transform = self.partition
        source = self.schema().find_field(column)
        return PartitionSpec(
            PartitionField(
                source_id=source.field_id,
                field_id=1000,
                transform=transform,
                name=f"{column}_{transform}",
            )
        )


def _schema(columns: tuple[Column, ...]) -> Schema:
    """Field IDs in the order the catalog assigns them: top-level columns, then list items."""

    nested = len(columns)
    fields = []
    for number, column in enumerate(columns, start=1):
        kind = column.type
        if isinstance(kind, ListType):
            nested += 1
            kind = ListType(nested, kind.element_type, element_required=kind.element_required)
        fields.append(NestedField(number, column.name, kind, column.required, doc=column.doc))
    return Schema(*fields)


def _list(element: PrimitiveType) -> ListType:
    return ListType(0, element, element_required=True)


def count_words(text: str) -> int:
    """Whitespace-separated words."""

    return len(text.split())


def _derive_word_count(rows: pa.Table) -> Mapping[str, Any]:
    counts = [count_words(value.as_py()) for value in rows.column("text")]
    return {"word_count": pa.array(counts, pa.int64())}


_STRING, _INT, _LONG, _DOUBLE = StringType(), IntegerType(), LongType(), DoubleType()
_TIME = TimestamptzType()
_STAMPS = (
    Column(COMMIT_COLUMN, _LONG, "Lakehouse commit that first exported the row"),
    Column(VERSION_COLUMN, _INT, "Schema version of this table that the row was written with"),
)

TABLES: tuple[TableDefinition, ...] = (
    TableDefinition(
        name="documents",
        kind="state",
        description="Every document with its lifecycle state and current version.",
        key=("document_id",),
        columns=(
            Column("document_id", _STRING, "Stable document ID"),
            Column("source", _STRING, "Source system"),
            Column("source_uri", _STRING, "Canonical URI in the source"),
            Column("lifecycle_state", _STRING, "active or deleted"),
            Column("current_version_id", _STRING, "Current content version", required=False),
            Column("content_sha256", _STRING, "Digest of the current version", required=False),
            Column("mime_type", _STRING, "MIME type of the current version", required=False),
            Column("size_bytes", _LONG, "Original size of the current version", required=False),
            Column("created_at", _TIME, "When the document was first ingested"),
            Column("updated_at", _TIME, "When its version or state last changed"),
        ),
        sort=("document_id",),
    ),
    TableDefinition(
        name="corpus_sets",
        kind="state",
        description="Every chunk set with the indexes that cover it now. Index entries disappear "
        "when garbage collection removes them from PostgreSQL.",
        key=("chunk_set_id",),
        columns=(
            Column("chunk_set_id", _STRING, "Chunks of one Silver artifact, one configuration"),
            Column("normalization_id", _STRING, "Silver artifact that was chunked"),
            Column("document_id", _STRING, "Document"),
            Column("version_id", _STRING, "Content version"),
            Column("chunking_fingerprint", _STRING, "Chunking configuration"),
            Column("normalized_at", _TIME, "When the Silver artifact was created"),
            Column("chunk_count", _INT, "Chunks in the set"),
            Column("token_count", _LONG, "Tokens in the set"),
            Column("chunks_sha256", _STRING, "Digest of the set's chunks"),
            Column("created_at", _TIME, "When the set was created"),
            Column("lexical_analyzers", _list(_STRING), "Analyzers with postings, sorted"),
            Column("embedding_model_ids", _list(_STRING), "Models with vectors, sorted"),
        ),
        sort=("chunk_set_id",),
    ),
    TableDefinition(
        name="normalized_documents",
        kind="history",
        description="Silver artifacts with their full text.",
        key=("normalization_id",),
        columns=(
            Column("normalization_id", _STRING, "Silver artifact"),
            Column("document_id", _STRING, "Document"),
            Column("version_id", _STRING, "Content version"),
            Column("run_id", _STRING, "Normalization run that created it"),
            Column("parser_version", _STRING, "Parser name@version"),
            Column("silver_schema_version", _STRING, "Schema version of the Silver artifact"),
            Column("fingerprint", _STRING, "Normalization configuration"),
            Column("title", _STRING, "Title"),
            Column("language", _STRING, "Detected language", required=False),
            Column("metadata", _STRING, "Source metadata as canonical JSON"),
            Column("text", _STRING, "Normalized text"),
            Column("char_count", _LONG, "Unicode code points in the text"),
            Column("text_sha256", _STRING, "Digest of the text"),
            Column("artifact_uri", _STRING, "Authoritative artifact in the Silver bucket"),
            Column("artifact_sha256", _STRING, "Digest of that artifact"),
            Column("artifact_bytes", _LONG, "Size of that artifact"),
            Column("created_at", _TIME, "When the artifact was created"),
            *_STAMPS,
        ),
        sort=("normalization_id",),
        partition=("created_at", MonthTransform()),
        evolutions=(
            Evolution(
                reason="Corpus statistics need document length in words, not only characters.",
                add=(Column("word_count", _LONG, "Whitespace-separated words", required=False),),
                derive=_derive_word_count,
            ),
        ),
    ),
    TableDefinition(
        name="chunks",
        kind="history",
        description="Every chunk with its text and position in the Silver text.",
        key=("chunk_id",),
        columns=(
            Column("chunk_id", _STRING, "Chunk"),
            Column("chunk_set_id", _STRING, "Set it belongs to"),
            Column("normalization_id", _STRING, "Silver artifact it was cut from"),
            Column("document_id", _STRING, "Document"),
            Column("version_id", _STRING, "Content version"),
            Column("chunking_fingerprint", _STRING, "Chunking configuration"),
            Column("chunk_index", _INT, "Position in the set, from 0"),
            Column("text", _STRING, "Exact slice of the Silver text"),
            Column("text_sha256", _STRING, "Digest of the text"),
            Column("token_count", _INT, "Tokens"),
            Column("start_offset", _INT, "First code point in the Silver text"),
            Column("end_offset", _INT, "Code point after the last"),
            Column("created_at", _TIME, "When the chunk set was created"),
            *_STAMPS,
        ),
        sort=("chunk_set_id", "chunk_index"),
        partition=("created_at", MonthTransform()),
    ),
    TableDefinition(
        name="embeddings",
        kind="history",
        description="Which vector each chunk got from which model. The vectors themselves stay "
        "in PostgreSQL and Qdrant.",
        key=("embedding_set_id", "chunk_id"),
        columns=(
            Column("embedding_set_id", _STRING, "Vectors of one chunk set, one configuration"),
            Column("chunk_set_id", _STRING, "Embedded chunk set"),
            Column("chunk_id", _STRING, "Embedded chunk"),
            Column("document_id", _STRING, "Document"),
            Column("version_id", _STRING, "Content version"),
            Column("chunk_index", _INT, "Position in the chunk set"),
            Column("text_sha256", _STRING, "Digest of the embedded text"),
            Column("model_id", _STRING, "Immutable model configuration"),
            Column("model", _STRING, "Model name@version"),
            Column("dimension", _INT, "Vector dimension"),
            Column("embedding_fingerprint", _STRING, "Embedding configuration"),
            Column("vector_sha256", _STRING, "Digest of the float32 vector"),
            Column("vector_norm", _DOUBLE, "Euclidean norm of the vector"),
            Column("run_id", _STRING, "Embedding run that created the set"),
            Column("created_at", _TIME, "When the embedding set was created"),
            *_STAMPS,
        ),
        sort=("embedding_set_id", "chunk_index"),
        partition=("created_at", MonthTransform()),
    ),
    TableDefinition(
        name="pipeline_facts",
        kind="history",
        description="One row per attempt of every finished pipeline run. A run that ended before "
        "its first attempt has one row without attempt columns.",
        key=("run_id", "attempt_number"),
        columns=(
            Column("run_id", _STRING, "Run"),
            Column("correlation_id", _STRING, "Request, command, or job that caused the run"),
            Column("stage", _STRING, "Pipeline stage, or unknown"),
            Column("document_id", _STRING, "Document, when the run had one", required=False),
            Column("input_type", _STRING, "Kind of input", required=False),
            Column("input_id", _STRING, "Input", required=False),
            Column("run_status", _STRING, "succeeded or failed"),
            Column("run_started_at", _TIME, "When the run started"),
            Column("run_finished_at", _TIME, "When the run finished", required=False),
            Column("attempt_count", _INT, "Attempts of the run"),
            Column("attempt_id", _STRING, "Attempt", required=False),
            Column("attempt_number", _INT, "Attempt number, from 1; 0 without an attempt"),
            Column("attempt_status", _STRING, "succeeded or failed", required=False),
            Column("outcome", _STRING, "created, unchanged, quarantined, failed", required=False),
            Column("duration_seconds", _DOUBLE, "Attempt duration", required=False),
            Column("byte_count", _LONG, "Bytes the attempt handled", required=False),
            Column("error_type", _STRING, "Exception type of a failed attempt", required=False),
            Column("started_at", _TIME, "When the attempt (or attempt-less run) started"),
            *_STAMPS,
        ),
        sort=("started_at", "run_id", "attempt_number"),
        partition=("started_at", DayTransform()),
    ),
    TableDefinition(
        name="evaluation_results",
        kind="history",
        description="One row per question of every recorded retrieval evaluation.",
        key=("evaluation_run_id", "example_id"),
        columns=(
            Column("evaluation_run_id", _STRING, "Evaluation run"),
            Column("dataset", _STRING, "Dataset file name"),
            Column("dataset_sha256", _STRING, "Digest of the dataset"),
            Column("configuration_fingerprint", _STRING, "Retrieval configuration"),
            Column("method", _STRING, "bm25, vector, or hybrid"),
            Column("reranker", _STRING, "Reranker name@version", required=False),
            Column("model", _STRING, "Embedding model name@version", required=False),
            Column("configuration", _STRING, "Retrieval configuration as canonical JSON"),
            Column("corpus_sha256", _STRING, "Digest of the evaluated corpus"),
            Column("k", _INT, "Rank cut-off of the metrics"),
            Column("query_count", _INT, "Questions scored"),
            Column("unanswerable", _INT, "Questions without a relevant chunk, not scored"),
            Column("example_id", _STRING, "Question"),
            Column("relevant_chunks", _INT, "Relevant chunks in the corpus"),
            Column("relevant_ranks", _list(_INT), "Ranks at which one was returned"),
            Column("recall", _DOUBLE, "Recall@k"),
            Column("precision", _DOUBLE, "Precision@k"),
            Column("mrr", _DOUBLE, "Reciprocal rank"),
            Column("ndcg", _DOUBLE, "nDCG@k"),
            Column("document_recall", _DOUBLE, "Recall@k over documents"),
            Column("document_mrr", _DOUBLE, "Reciprocal rank over documents"),
            Column("evaluated_at", _TIME, "When the evaluation was recorded"),
            *_STAMPS,
        ),
        sort=("evaluated_at", "evaluation_run_id", "example_id"),
    ),
)
TABLE_NAMES = tuple(table.name for table in TABLES)
