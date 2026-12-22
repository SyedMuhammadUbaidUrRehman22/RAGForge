"""Reproducing the corpus that a past evaluation measured.

An evaluation run records only the digest of its corpus (`Corpus.digest`). PostgreSQL cannot
rebuild that corpus later, because documents change and garbage collection removes index sets.
The `documents` and `corpus_sets` tables as of the right commit hold exactly what
`RetrievalService.corpus` read, so applying its selection rule to them and getting the
recorded digest proves that this is the corpus.

A pin remembers such a commit. The evaluation happened between two syncs, so only the commits
around the one that exported it can show its corpus; if none of them does, the corpus changed
before it was exported and the pin says `diverged`. Every table of a pinned commit is tagged,
so that snapshot expiry, also expiry run by another engine, keeps the whole commit. The tags
are made before the pin row and removed after its release, so a crash leaves at most stray
tags, which protect too much and never too little.

`pin_pending` and `release` take the writer lock, which is not reentrant: do not call them
from inside `Lakehouse.write` or `.exclusive`.
"""

import hashlib
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import orjson
from pydantic import BaseModel, ValidationError
from pyiceberg.expressions import BooleanExpression, In
from sqlalchemy import Connection, text

from ragforge.domain.contracts import Chunk, EvaluationPin, LakehouseCommit
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.domain.identity import embedding_model_id
from ragforge.lakehouse.store import EVALUATION_TAG, Lakehouse, table_operation
from ragforge.processing.chunking.chunk_sets import chunks_digest
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER
from ragforge.retrieval.service import Corpus

_CHUNK_FIELDS = (
    "chunk_id",
    "chunk_set_id",
    "normalization_id",
    "document_id",
    "version_id",
    "chunking_fingerprint",
    "chunk_index",
    "text",
    "text_sha256",
    "token_count",
    "start_offset",
    "end_offset",
)
# Exported evaluations without a pin, with what is needed to select their corpus.
_PENDING = """
SELECT x.entity_id AS evaluation_run_id, x.commit_id, e.corpus_sha256, c.configuration
FROM lakehouse_exports x
JOIN evaluation_runs e ON e.evaluation_run_id = x.entity_id
JOIN retrieval_configurations c ON c.fingerprint = e.fingerprint
WHERE x.table_name = 'evaluation_results' AND NOT EXISTS (
    SELECT 1 FROM lakehouse_evaluation_pins p WHERE p.evaluation_run_id = x.entity_id
)
ORDER BY x.commit_id, e.created_at, x.entity_id
"""
_PREVIOUS = (
    "SELECT commit_id FROM lakehouse_commits WHERE complete AND expired_at IS NULL "
    "AND commit_id < :id ORDER BY commit_id DESC LIMIT 1"
)
_FOLLOWING = (
    "SELECT commit_id FROM lakehouse_commits WHERE complete AND expired_at IS NULL "
    "AND commit_id > :id ORDER BY commit_id LIMIT 1"
)


class ReproducedCorpus(BaseModel):
    evaluation_run_id: UUID
    commit_id: int
    source_time: datetime
    corpus_sha256: str
    chunking_fingerprint: str
    documents: int
    chunk_sets: int
    chunks: int
    tokens: int


def _one_of(column: str, values: set[str]) -> BooleanExpression:
    """Rows whose `column` holds one of `values`."""

    # PyIceberg's constructor takes these two, but its types say otherwise.
    return cast(Callable[[str, set[str]], BooleanExpression], In)(column, values)


@dataclass(frozen=True)
class _Parameters:
    """What `RetrievalService.corpus` selects by."""

    chunking_fingerprint: str
    analyzer: str
    model_id: UUID | None

    @classmethod
    def of(cls, configuration: Mapping[str, Any]) -> "_Parameters":
        model = configuration.get("model_fingerprint")
        return cls(
            configuration["chunking_fingerprint"],
            # The service selects by its analyzer also for vector-only retrieval.
            configuration.get("analyzer", DEFAULT_ANALYZER.analyzer_version),
            embedding_model_id(model) if model else None,
        )


@dataclass(frozen=True)
class _Selection:
    corpus: Corpus
    sets: tuple[dict[str, Any], ...]
    """The `corpus_sets` rows of the corpus, in its order."""
    source_uris: Mapping[str, str]
    """By document ID, for every active document."""


class _Reader:
    """Reads for one call. Commits often share a snapshot, which is then read once."""

    def __init__(self, lakehouse: Lakehouse) -> None:
        self.lakehouse = lakehouse
        self._rows: dict[tuple[object, ...], list[dict[str, Any]]] = {}

    def rows(
        self,
        commit: LakehouseCommit,
        name: str,
        where: BooleanExpression,
        fields: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        key = (name, commit.tables[name].snapshot_id, repr(where), fields)
        if key not in self._rows:
            self._rows[key] = self.lakehouse.read(commit, name, where, fields).to_pylist()
        return self._rows[key]

    def select(self, commit: LakehouseCommit, parameters: _Parameters) -> _Selection:
        """The corpus `RetrievalService.corpus` would have selected from this commit."""

        active = {
            row["current_version_id"]: row
            for row in self.rows(
                commit,
                "documents",
                _one_of("lifecycle_state", {"active"}),
                ("document_id", "current_version_id", "source_uri"),
            )
        }
        latest: dict[str, dict[str, Any]] = {}
        for row in self.rows(
            commit,
            "corpus_sets",
            _one_of("chunking_fingerprint", {parameters.chunking_fingerprint}),
            (
                "chunk_set_id",
                "normalization_id",
                "document_id",
                "version_id",
                "normalized_at",
                "chunk_count",
                "chunks_sha256",
                "lexical_analyzers",
                "embedding_model_ids",
            ),
        ):
            document = active.get(row["version_id"])
            if document is None or document["document_id"] != row["document_id"]:
                continue
            held = latest.get(row["version_id"])
            if held is None or _recency(row) > _recency(held):
                latest[row["version_id"]] = row
        sets = tuple(sorted(latest.values(), key=lambda row: row["chunk_set_id"]))
        model = str(parameters.model_id)
        corpus = Corpus(
            parameters.chunking_fingerprint,
            tuple(UUID(row["chunk_set_id"]) for row in sets),
            tuple(
                UUID(row["chunk_set_id"])
                for row in sets
                if parameters.analyzer in row["lexical_analyzers"]
            ),
            tuple(UUID(row["chunk_set_id"]) for row in sets if model in row["embedding_model_ids"]),
        )
        return _Selection(
            corpus, sets, {row["document_id"]: row["source_uri"] for row in active.values()}
        )

    def holds_content(self, commit: LakehouseCommit, selection: _Selection) -> bool:
        """Whether the commit has every chunk and Silver text of the selection.

        A batched sync exports them over several commits, after the state tables.
        """

        chunk_counts = Counter(
            row["chunk_set_id"]
            for row in self.rows(
                commit,
                "chunks",
                _one_of("chunk_set_id", {row["chunk_set_id"] for row in selection.sets}),
                ("chunk_set_id",),
            )
        )
        texts = {
            row["normalization_id"]
            for row in self.rows(
                commit,
                "normalized_documents",
                _one_of("normalization_id", {row["normalization_id"] for row in selection.sets}),
                ("normalization_id",),
            )
        }
        return all(
            chunk_counts[row["chunk_set_id"]] == row["chunk_count"]
            and row["normalization_id"] in texts
            for row in selection.sets
        )


def _recency(row: Mapping[str, Any]) -> tuple[datetime, str]:
    # PostgreSQL orders UUIDs like their lowercase text.
    return row["normalized_at"], row["normalization_id"]


class EvaluationCorpora:
    """Pins evaluations to the commits that reproduce their corpora, and reads them back."""

    def __init__(self, lakehouse: Lakehouse) -> None:
        self.lakehouse = lakehouse

    # Pins -------------------------------------------------------------------------------

    def pin_pending(self) -> list[EvaluationPin]:
        """Pin every exported evaluation that can be decided now.

        Returns the pins made or marked diverged by this call. An evaluation stays pending
        while the sync that exported it has not completed and no commit matches yet.
        """

        with self.lakehouse.engine.connect() as connection:
            if not connection.execute(text(_PENDING)).first():
                return []
        decided: list[EvaluationPin] = []
        with self.lakehouse.exclusive() as connection:
            with connection.begin():
                pending = connection.execute(text(_PENDING)).mappings().all()
            reader = _Reader(self.lakehouse)
            for row in pending:
                pin = self._decide(connection, reader, row)
                if pin is not None:
                    decided.append(pin)
        return decided

    def _decide(
        self, connection: Connection, reader: _Reader, pending: Mapping[Any, Any]
    ) -> EvaluationPin | None:
        parameters = _Parameters.of(pending["configuration"])
        exporting = self.lakehouse.commit(pending["commit_id"])
        following = None if exporting.complete else self._neighbour(_FOLLOWING, exporting)
        # The exporting commit comes first: it also holds the evaluation's results.
        for candidate in (exporting, following, self._neighbour(_PREVIOUS, exporting)):
            if candidate is None or candidate.expired_at is not None:
                continue
            selection = reader.select(candidate, parameters)
            if selection.corpus.digest == pending["corpus_sha256"] and reader.holds_content(
                candidate, selection
            ):
                self._tag(candidate, pending["evaluation_run_id"])
                return self._insert(connection, pending, parameters, candidate, selection)
        if not exporting.complete and following is None:
            return None
        return self._insert(connection, pending, parameters, None, None)

    def _neighbour(self, statement: str, commit: LakehouseCommit) -> LakehouseCommit | None:
        with self.lakehouse.engine.connect() as connection:
            found = connection.scalar(text(statement), {"id": commit.commit_id})
        return None if found is None else self.lakehouse.commit(found)

    def _tag(self, commit: LakehouseCommit, evaluation: UUID) -> None:
        for name, state in commit.tables.items():
            table = self.lakehouse.table(name)
            if table.metadata.snapshot_by_id(state.snapshot_id) is None:
                raise ArtifactIntegrityError(
                    f"lakehouse table {name} no longer has the snapshot of commit "
                    f"{commit.commit_id}"
                )
            with table_operation("tag", name):
                table.manage_snapshots().create_tag(
                    state.snapshot_id, f"{EVALUATION_TAG}{evaluation}"
                ).commit()

    @staticmethod
    def _insert(
        connection: Connection,
        pending: Mapping[Any, Any],
        parameters: _Parameters,
        commit: LakehouseCommit | None,
        selection: _Selection | None,
    ) -> EvaluationPin:
        note = None
        if commit is None:
            note = (
                f"no commit around commit {pending['commit_id']}, which exported the "
                "evaluation, holds its corpus"
            )
        with connection.begin():
            row = (
                connection.execute(
                    text(
                        "INSERT INTO lakehouse_evaluation_pins (evaluation_run_id, status, "
                        "commit_id, corpus_sha256, chunking_fingerprint, analyzer, model_id, "
                        "chunk_set_count, chunk_count, note) VALUES (:evaluation, :status, "
                        ":commit, :corpus, :chunking, :analyzer, :model, :sets, :chunks, :note) "
                        "RETURNING *"
                    ),
                    {
                        "evaluation": pending["evaluation_run_id"],
                        "status": "diverged" if commit is None else "pinned",
                        "commit": None if commit is None else commit.commit_id,
                        "corpus": pending["corpus_sha256"],
                        "chunking": parameters.chunking_fingerprint,
                        "analyzer": parameters.analyzer,
                        "model": parameters.model_id,
                        "sets": None if selection is None else len(selection.sets),
                        "chunks": None
                        if selection is None
                        else sum(item["chunk_count"] for item in selection.sets),
                        "note": note,
                    },
                )
                .mappings()
                .one()
            )
        return EvaluationPin.model_validate(dict(row))

    def pins(self) -> list[EvaluationPin]:
        with self.lakehouse.engine.connect() as connection:
            rows = connection.execute(
                text(
                    "SELECT * FROM lakehouse_evaluation_pins ORDER BY created_at, evaluation_run_id"
                )
            ).mappings()
            return [EvaluationPin.model_validate(dict(row)) for row in rows]

    def pin(self, evaluation_run_id: UUID) -> EvaluationPin:
        with self.lakehouse.engine.connect() as connection:
            row = (
                connection.execute(
                    text("SELECT * FROM lakehouse_evaluation_pins WHERE evaluation_run_id = :id"),
                    {"id": evaluation_run_id},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Evaluation pin", evaluation_run_id)
        return EvaluationPin.model_validate(dict(row))

    def release(self, evaluation_run_id: UUID, note: str) -> EvaluationPin:
        """Give a pinned evaluation's commit up to snapshot retention."""

        if not note.strip():
            raise ValueError("releasing an evaluation pin needs a note that says why")
        self.pin(evaluation_run_id)
        with self.lakehouse.exclusive() as connection:
            with connection.begin():
                row = (
                    connection.execute(
                        text(
                            "UPDATE lakehouse_evaluation_pins SET status = 'released', "
                            "note = :note, updated_at = now() "
                            "WHERE evaluation_run_id = :id AND status = 'pinned' RETURNING *"
                        ),
                        {"id": evaluation_run_id, "note": note.strip()},
                    )
                    .mappings()
                    .first()
                )
            if row is None:
                status = self.pin(evaluation_run_id).status
                raise ConflictError(
                    f"evaluation {evaluation_run_id} cannot be released: its pin is {status}"
                )
            released = EvaluationPin.model_validate(dict(row))
            self._untag(released)
        return released

    def _untag(self, pin: EvaluationPin) -> None:
        assert pin.commit_id is not None
        tag = f"{EVALUATION_TAG}{pin.evaluation_run_id}"
        for name in self.lakehouse.commit(pin.commit_id).tables:
            table = self.lakehouse.table(name)
            if tag in table.metadata.refs:
                with table_operation("untag", name):
                    table.manage_snapshots().remove_tag(tag).commit()

    # Reading a pinned corpus ------------------------------------------------------------

    def commit_of(self, evaluation_run_id: UUID) -> LakehouseCommit:
        """The commit that reproduces the evaluation's corpus."""

        return self.lakehouse.commit(_pinned_commit(self.pin(evaluation_run_id)))

    def reproduce(self, evaluation_run_id: UUID) -> ReproducedCorpus:
        """Rebuild the corpus from Iceberg and prove that it is the evaluated one."""

        reproduced, _ = self._reproduce(evaluation_run_id)
        return reproduced

    def export(self, evaluation_run_id: UUID, path: Path) -> ReproducedCorpus:
        """Reproduce the corpus and write it as JSON Lines, one chunk per line.

        The file is replaced as a whole, and only after every check passed.
        """

        reproduced, records = self._reproduce(evaluation_run_id)
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as file:
                for record in records:
                    file.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return reproduced

    def _reproduce(self, evaluation_run_id: UUID) -> tuple[ReproducedCorpus, list[dict[str, Any]]]:
        pin = self.pin(evaluation_run_id)
        commit = self.lakehouse.commit(_pinned_commit(pin))
        parameters = _Parameters(pin.chunking_fingerprint, pin.analyzer, pin.model_id)
        selection = _Reader(self.lakehouse).select(commit, parameters)
        if selection.corpus.digest != pin.corpus_sha256:
            raise ArtifactIntegrityError(
                f"lakehouse commit {commit.commit_id} no longer reproduces the corpus of "
                f"evaluation {evaluation_run_id}"
            )
        records = self._verified_chunks(commit, selection)
        reproduced = ReproducedCorpus(
            evaluation_run_id=evaluation_run_id,
            commit_id=commit.commit_id,
            source_time=commit.source_time,
            corpus_sha256=selection.corpus.digest,
            chunking_fingerprint=parameters.chunking_fingerprint,
            documents=len({row["document_id"] for row in selection.sets}),
            chunk_sets=len(selection.sets),
            chunks=len(records),
            tokens=sum(record["token_count"] for record in records),
        )
        return reproduced, records

    def _verified_chunks(
        self, commit: LakehouseCommit, selection: _Selection
    ) -> list[dict[str, Any]]:
        """The corpus's chunks in export order, each checked against its digests and source."""

        silver = {
            row["normalization_id"]: row
            for row in self.lakehouse.read(
                commit,
                "normalized_documents",
                _one_of("normalization_id", {row["normalization_id"] for row in selection.sets}),
                ("normalization_id", "title", "text"),
            ).to_pylist()
        }
        chunks: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in self.lakehouse.read(
            commit,
            "chunks",
            _one_of("chunk_set_id", {row["chunk_set_id"] for row in selection.sets}),
            _CHUNK_FIELDS,
        ).to_pylist():
            chunks[row["chunk_set_id"]].append(row)
        records: list[dict[str, Any]] = []
        for chunk_set in selection.sets:
            source = silver.get(chunk_set["normalization_id"])
            if source is None:
                raise ArtifactIntegrityError(
                    f"normalization {chunk_set['normalization_id']} is missing from lakehouse "
                    f"commit {commit.commit_id}"
                )
            rows = sorted(chunks[chunk_set["chunk_set_id"]], key=lambda row: row["chunk_index"])
            _verify(commit, chunk_set, rows, source["text"])
            records.extend(
                {
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "version_id": row["version_id"],
                    "source_uri": selection.source_uris[row["document_id"]],
                    "title": source["title"],
                    "chunk_index": row["chunk_index"],
                    "token_count": row["token_count"],
                    "start_offset": row["start_offset"],
                    "end_offset": row["end_offset"],
                    "text": row["text"],
                }
                for row in rows
            )
        return records


def _pinned_commit(pin: EvaluationPin) -> int:
    if pin.status != "pinned" or pin.commit_id is None:
        reason = (
            "no lakehouse commit holds its corpus"
            if pin.status == "diverged"
            else "its commit was given up to snapshot retention"
        )
        raise ConflictError(f"evaluation {pin.evaluation_run_id} is {pin.status}: {reason}")
    return pin.commit_id


def _verify(
    commit: LakehouseCommit,
    chunk_set: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    silver_text: str,
) -> None:
    """Prove that these rows are the chunks of the set, cut from this Silver text."""

    where = f"in lakehouse commit {commit.commit_id}"
    set_id = chunk_set["chunk_set_id"]
    if len(rows) != chunk_set["chunk_count"]:
        raise ArtifactIntegrityError(
            f"chunk set {set_id} has {len(rows)} chunks {where}, not {chunk_set['chunk_count']}"
        )
    built: list[Chunk] = []
    for row in rows:
        chunk = row["chunk_id"]
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ArtifactIntegrityError(f"chunk {chunk} does not match its text digest {where}")
        if row["text"] != silver_text[row["start_offset"] : row["end_offset"]]:
            raise ArtifactIntegrityError(
                f"chunk {chunk} is not the recorded slice of normalization "
                f"{chunk_set['normalization_id']} {where}"
            )
        fields = dict(row)
        fields["fingerprint"] = fields.pop("chunking_fingerprint")
        try:
            built.append(Chunk.model_validate(fields))
        except ValidationError:  # its message would quote the text, so it is left out
            raise ArtifactIntegrityError(f"chunk {chunk} is not a valid chunk {where}") from None
    if chunks_digest(tuple(built)) != chunk_set["chunks_sha256"]:
        raise ArtifactIntegrityError(
            f"chunk set {set_id} does not match its recorded digest {where}"
        )
