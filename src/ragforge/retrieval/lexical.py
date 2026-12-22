"""Lexical indexing of chunk sets and BM25 scoring over a corpus.

Postings are content-addressed by `(analyzer, chunk text SHA-256)`: indexing a
chunk set analyzes only texts that no earlier chunk set contributed. A
`lexical_index_sets` row marks a chunk set as fully indexed, which is what makes
it part of a BM25 corpus.

BM25 uses Lucene's IDF, `ln(1 + (N - df + 0.5) / (df + 0.5))`, with N, df, and
the average length computed over the chunks of the queried corpus, so scores are
corpus-relative. Each distinct query term counts once. Scores are summed with
`math.fsum` in term order, so rankings are reproducible.
"""

import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from uuid import UUID, uuid5

from pydantic import BaseModel
from sqlalchemy import Connection, Engine, text

from ragforge.config import Settings
from ragforge.domain.contracts import Chunk
from ragforge.domain.errors import ArtifactIntegrityError, ConflictError, NotFoundError
from ragforge.processing.chunking import chunks_digest
from ragforge.processing.chunking.service import CHUNK_COLUMNS
from ragforge.processing.stage import Checkpoint, Outcome, announcement, run_stage, succeed
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER, Analyzer
from ragforge.storage.database import make_engine
from ragforge.storage.garbage import share_content
from ragforge.storage.runs import RunSubject

STAGE = "lexical_indexing"
DEFAULT_K1 = 1.2
DEFAULT_B = 0.75


class LexicalIndexResult(BaseModel):
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    run_id: UUID
    correlation_id: UUID
    outcome: Outcome
    analyzer: str
    chunk_count: int
    new_text_count: int
    attempts: int


@dataclass(frozen=True)
class _Source:
    chunk_set_id: UUID
    document_id: UUID
    version_id: UUID
    chunk_count: int
    chunks_sha256: str


class LexicalIndexService:
    def __init__(
        self,
        engine: Engine,
        settings: Settings,
        analyzer: Analyzer = DEFAULT_ANALYZER,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.settings = settings
        self.analyzer = analyzer
        self.sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> "LexicalIndexService":
        return cls(make_engine(settings), settings)

    def index(self, chunk_set: UUID, correlation_id: UUID | None = None) -> LexicalIndexResult:
        """Record postings for every chunk text of a chunk set that has none yet."""

        source = self._source(chunk_set)
        execution = run_stage(
            self.engine,
            STAGE,
            lambda run, attempt, started: self._attempt(source, run, attempt, started),
            max_attempts=self.settings.lexical_indexing_max_attempts,
            backoff_seconds=self.settings.retry_backoff_seconds,
            sleep=self.sleep,
            correlation_id=correlation_id,
            subject=RunSubject("chunk_set", str(source.chunk_set_id), source.document_id),
            context={
                "document_id": str(source.document_id),
                "chunk_set_id": str(source.chunk_set_id),
                "analyzer": self.analyzer.analyzer_version,
            },
        )
        with self.engine.connect() as connection:
            new = connection.scalar(
                text(
                    "SELECT new_text_count FROM lexical_index_sets "
                    "WHERE chunk_set_id = :id AND analyzer = :analyzer"
                ),
                {"id": chunk_set, "analyzer": self.analyzer.analyzer_version},
            )
        return LexicalIndexResult(
            chunk_set_id=source.chunk_set_id,
            document_id=source.document_id,
            version_id=source.version_id,
            run_id=execution.run_id,
            correlation_id=execution.correlation_id,
            outcome=execution.outcome,
            analyzer=self.analyzer.analyzer_version,
            chunk_count=source.chunk_count,
            new_text_count=int(new or 0),
            attempts=execution.attempts,
        )

    def checkpoint(self, chunk_set: UUID) -> Checkpoint:
        """Whether a chunk set already has postings under the analyzer. Reads metadata only.

        The lexical index set is keyed by the chunk set, so that is also its output identity.
        """

        self._source(chunk_set)
        return Checkpoint(
            STAGE, chunk_set, chunk_set, None, "done" if self._indexed(chunk_set) else "pending"
        )

    def _source(self, chunk_set: UUID) -> _Source:
        with self.engine.connect() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT s.chunk_set_id, s.document_id, s.version_id, s.chunk_count, "
                        "s.chunks_sha256, d.lifecycle_state FROM chunk_sets s "
                        "JOIN documents d USING (document_id) WHERE s.chunk_set_id = :id"
                    ),
                    {"id": chunk_set},
                )
                .mappings()
                .first()
            )
        if row is None:
            raise NotFoundError("Chunk set", chunk_set)
        if row["lifecycle_state"] == "deleted":
            raise ConflictError("document is deleted; ingest it again to reactivate it")
        return _Source(
            row["chunk_set_id"],
            row["document_id"],
            row["version_id"],
            row["chunk_count"],
            row["chunks_sha256"],
        )

    def _attempt(self, source: _Source, run: UUID, attempt: UUID, started: float) -> Outcome:
        analyzer = self.analyzer.analyzer_version
        if self._indexed(source.chunk_set_id):
            with self.engine.begin() as connection:
                succeed(connection, run, attempt, started, "unchanged", byte_count=0)
            return "unchanged"
        chunks = self._read_chunks(source)
        texts = {chunk.text_sha256: chunk.text for chunk in chunks}
        with self.engine.connect() as connection:
            known = self._known(connection, analyzer, texts)
        analyzed = {
            sha: Counter(self.analyzer.terms(body))
            for sha, body in sorted(texts.items())
            if sha not in known
        }
        outcome: Outcome = "unchanged"
        with self.engine.begin() as connection:
            lock = uuid5(source.chunk_set_id, f"{STAGE}:{analyzer}")
            connection.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": int.from_bytes(lock.bytes[:8], signed=True)},
            )
            share_content(connection)
            if not self._indexed(source.chunk_set_id, connection):
                # Garbage collection may have removed known texts since they were read.
                if known:
                    for sha in sorted(known - self._known(connection, analyzer, known)):
                        analyzed[sha] = Counter(self.analyzer.terms(texts[sha]))
                added = self._insert_texts(connection, analyzer, run, analyzed)
                connection.execute(
                    text(
                        "INSERT INTO lexical_index_sets (chunk_set_id, analyzer, run_id, "
                        "chunk_count, unique_text_count, new_text_count) "
                        "VALUES (:id, :analyzer, :run, :count, :unique, :new)"
                    ),
                    {
                        "id": source.chunk_set_id,
                        "analyzer": analyzer,
                        "run": run,
                        "count": len(chunks),
                        "unique": len(texts),
                        "new": added,
                    },
                )
                outcome = "created"
            byte_count = sum(len(body.encode()) for body in texts.values())
            succeed(
                connection,
                run,
                attempt,
                started,
                outcome,
                byte_count,
                announcement(self.settings, source.version_id, source.chunk_set_id),
            )
        return outcome

    @staticmethod
    def _known(connection: Connection, analyzer: str, digests: Iterable[str]) -> set[str]:
        """The texts among `digests` that already have postings under `analyzer`."""

        return set(
            connection.scalars(
                text(
                    "SELECT text_sha256 FROM lexical_texts WHERE analyzer = :analyzer "
                    "AND text_sha256 = ANY(CAST(:digests AS text[]))"
                ),
                {"analyzer": analyzer, "digests": sorted(digests)},
            )
        )

    def _indexed(self, chunk_set: UUID, connection: Connection | None = None) -> bool:
        query = text(
            "SELECT 1 FROM lexical_index_sets WHERE chunk_set_id = :id AND analyzer = :analyzer"
        )
        parameters = {"id": chunk_set, "analyzer": self.analyzer.analyzer_version}
        if connection is not None:
            return bool(connection.scalar(query, parameters))
        with self.engine.connect() as own:
            return bool(own.scalar(query, parameters))

    def _read_chunks(self, source: _Source) -> tuple[Chunk, ...]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                text(f"SELECT {CHUNK_COLUMNS} WHERE c.chunk_set_id = :id ORDER BY c.chunk_index"),
                {"id": source.chunk_set_id},
            ).mappings()
            chunks = tuple(Chunk.model_validate(dict(row)) for row in rows)
        if len(chunks) != source.chunk_count or chunks_digest(chunks) != source.chunks_sha256:
            raise ArtifactIntegrityError(
                f"chunks of chunk set {source.chunk_set_id} do not match its recorded digest"
            )
        return chunks

    @staticmethod
    def _insert_texts(
        connection: Connection, analyzer: str, run: UUID, analyzed: dict[str, Counter[str]]
    ) -> int:
        """Insert texts and postings; texts another writer stored first are kept. Returns rows."""

        if not analyzed:
            return 0
        digests = sorted(analyzed)
        added = set(
            connection.scalars(
                text(
                    "INSERT INTO lexical_texts (analyzer, text_sha256, term_count, unique_terms, "
                    "run_id) SELECT :analyzer, t.sha, t.total, t.uniq, :run FROM "
                    "unnest(CAST(:digests AS text[]), CAST(:totals AS int[]), "
                    "CAST(:uniques AS int[])) AS t(sha, total, uniq) "
                    "ON CONFLICT DO NOTHING RETURNING text_sha256"
                ),
                {
                    "analyzer": analyzer,
                    "run": run,
                    "digests": digests,
                    "totals": [sum(analyzed[sha].values()) for sha in digests],
                    "uniques": [len(analyzed[sha]) for sha in digests],
                },
            )
        )
        postings = [
            (term, sha, frequency)
            for sha in sorted(added)
            for term, frequency in sorted(analyzed[sha].items())
        ]
        if postings:
            connection.execute(
                text(
                    "INSERT INTO lexical_postings (analyzer, term, text_sha256, term_frequency) "
                    "SELECT :analyzer, t.term, t.sha, t.tf FROM unnest(CAST(:terms AS text[]), "
                    "CAST(:digests AS text[]), CAST(:tfs AS int[])) AS t(term, sha, tf)"
                ),
                {
                    "analyzer": analyzer,
                    "terms": [p[0] for p in postings],
                    "digests": [p[1] for p in postings],
                    "tfs": [p[2] for p in postings],
                },
            )
        return len(added)


@dataclass(frozen=True)
class BM25Parameters:
    k1: float = DEFAULT_K1
    b: float = DEFAULT_B

    def __post_init__(self) -> None:
        if not (0 <= self.k1 <= 10 and 0 <= self.b <= 1):
            raise ValueError("BM25 requires 0 <= k1 <= 10 and 0 <= b <= 1")


def bm25_search(
    connection: Connection,
    analyzer: Analyzer,
    parameters: BM25Parameters,
    chunk_sets: Sequence[UUID],
    query: str,
    limit: int,
) -> list[tuple[UUID, float]]:
    """Rank the chunks of `chunk_sets` (all lexically indexed) for `query`.

    Returns `(chunk_id, score)` pairs by descending score, ties by chunk ID.
    """

    terms = sorted(set(analyzer.terms(query)))
    if not terms or not chunk_sets:
        return []
    version = analyzer.analyzer_version
    corpus = {"sets": list(chunk_sets), "analyzer": version}
    stats = connection.execute(
        text(
            "SELECT count(*), coalesce(avg(t.term_count), 0) FROM chunks c "
            "JOIN lexical_texts t ON t.analyzer = :analyzer AND t.text_sha256 = c.text_sha256 "
            "WHERE c.chunk_set_id = ANY(CAST(:sets AS uuid[]))"
        ),
        corpus,
    ).one()
    total, average = int(stats[0]), float(stats[1])
    if total == 0:
        return []
    rows = connection.execute(
        text(
            "SELECT c.chunk_id, p.term, p.term_frequency, t.term_count FROM chunks c "
            "JOIN lexical_postings p ON p.analyzer = :analyzer AND p.text_sha256 = c.text_sha256 "
            "JOIN lexical_texts t ON t.analyzer = :analyzer AND t.text_sha256 = c.text_sha256 "
            "WHERE c.chunk_set_id = ANY(CAST(:sets AS uuid[])) "
            "AND p.term = ANY(CAST(:terms AS text[]))"
        ),
        {**corpus, "terms": terms},
    ).all()
    frequency: Counter[str] = Counter(row.term for row in rows)
    idf = {term: math.log(1 + (total - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}
    contributions: dict[UUID, dict[str, float]] = {}
    k1, b = parameters.k1, parameters.b
    norm = average or 1.0
    for row in rows:
        tf = row.term_frequency
        weight = idf[row.term] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * row.term_count / norm))
        contributions.setdefault(row.chunk_id, {})[row.term] = weight
    scored = [
        (chunk, math.fsum(weights[term] for term in sorted(weights)))
        for chunk, weights in contributions.items()
    ]
    scored.sort(key=lambda item: (-item[1], str(item[0])))
    return scored[:limit]
