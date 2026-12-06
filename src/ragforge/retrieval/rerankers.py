"""Rerankers rescore the top candidates of a first-stage ranking.

- `proximity@1`: deterministic and dependency-free. It rewards chunks that
  contain more of the query's distinct terms, close together.
- Cross-encoders: pinned Sentence Transformers `CrossEncoder` models declared in
  settings, loaded lazily from the optional `ml` extra.

A reranker's configuration is part of the retrieval fingerprint; its version
must be bumped whenever its scores change for any input.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from pydantic import BaseModel, JsonValue

from ragforge.config import CrossEncoderSpec, Settings
from ragforge.retrieval.analyzer import DEFAULT_ANALYZER, Analyzer


class Reranker(ABC):
    name: str
    version: int
    description: ClassVar[str]

    @property
    def reranker(self) -> str:
        return f"{self.name}@{self.version}"

    @abstractmethod
    def configuration(self) -> dict[str, JsonValue]: ...

    @abstractmethod
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One score per text; higher is more relevant."""


def minimal_window(positions: Sequence[Sequence[int]]) -> int:
    """Length of the shortest span of positions containing one position of every list."""

    events = sorted((p, i) for i, ps in enumerate(positions) for p in ps)
    if not events:
        raise ValueError("every term needs at least one position")
    needed, counts, covered = len(positions), [0] * len(positions), 0
    best, left = events[-1][0] - events[0][0] + 1, 0
    for position, term in events:
        counts[term] += 1
        if counts[term] == 1:
            covered += 1
        while covered == needed:
            best = min(best, position - events[left][0] + 1)
            counts[events[left][1]] -= 1
            if counts[events[left][1]] == 0:
                covered -= 1
            left += 1
    return best


class ProximityReranker(Reranker):
    """`proximity@1`: `coverage * (1 + proximity_weight * matched / window)`.

    `coverage` is the share of distinct query terms that occur in the chunk, and
    `window` is the shortest run of chunk terms containing every matched term, so
    the bonus is 1 when the matched terms are adjacent.
    """

    description = "Query-term coverage and proximity; deterministic, no download"
    PROXIMITY_WEIGHT: ClassVar[float] = 0.5

    def __init__(self, analyzer: Analyzer = DEFAULT_ANALYZER) -> None:
        self.name = "proximity"
        self.version = 1
        self._analyzer = analyzer

    def configuration(self) -> dict[str, JsonValue]:
        return {
            "reranker": self.reranker,
            "analyzer": self._analyzer.analyzer_version,
            "proximity_weight": self.PROXIMITY_WEIGHT,
        }

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        wanted = sorted(set(self._analyzer.terms(query)))
        return [self._score(wanted, self._analyzer.terms(body)) for body in texts]

    def _score(self, wanted: list[str], terms: list[str]) -> float:
        if not wanted:
            return 0.0
        positions: dict[str, list[int]] = {term: [] for term in wanted}
        for index, term in enumerate(terms):
            if term in positions:
                positions[term].append(index)
        matched = [p for p in positions.values() if p]
        if not matched:
            return 0.0
        coverage = len(matched) / len(wanted)
        proximity = len(matched) / minimal_window(matched)
        return coverage * (1 + self.PROXIMITY_WEIGHT * proximity)


Loader = Callable[[CrossEncoderSpec], Any]


def _load_cross_encoder(spec: CrossEncoderSpec) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:  # pragma: no cover - depends on the installed extras
        raise RuntimeError("Cross-encoders require the `ml` extra: uv sync --extra ml") from error
    return CrossEncoder(
        spec.model_name,
        revision=spec.revision,
        device=spec.device,
        max_length=spec.max_input_tokens,
    )


class CrossEncoderReranker(Reranker):
    """A pinned cross-encoder; inputs beyond `max_input_tokens` are truncated by the model."""

    description = "Sentence Transformers cross-encoder pinned to a repository revision"

    def __init__(
        self, spec: CrossEncoderSpec, loader: Loader = _load_cross_encoder, batch_size: int = 32
    ) -> None:
        self.name = spec.name
        self.version = spec.version
        self.spec = spec
        self._loader = loader
        self._batch_size = batch_size
        self._model: Any = None

    def configuration(self) -> dict[str, JsonValue]:
        return {
            "reranker": self.reranker,
            "provider": "sentence-transformers",
            "model_name": self.spec.model_name,
            "revision": self.spec.revision,
            "max_input_tokens": self.spec.max_input_tokens,
        }

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        if self._model is None:
            self._model = self._loader(self.spec)
        scores = self._model.predict(
            [(query, body) for body in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(value) for value in scores]


class RerankerInfo(BaseModel):
    reranker: str
    name: str
    version: int
    description: str
    configuration: dict[str, JsonValue]


class RerankerRegistry:
    def __init__(self) -> None:
        self._rerankers: dict[str, Reranker] = {}

    def register(self, reranker: Reranker) -> None:
        if reranker.reranker in self._rerankers:
            raise ValueError(f"reranker {reranker.reranker} is already registered")
        self._rerankers[reranker.reranker] = reranker

    def resolve(self, selector: str) -> Reranker:
        """Select `name` (latest version) or `name@version`."""

        if "@" in selector:
            found = self._rerankers.get(selector)
        else:
            versions = [r for r in self._rerankers.values() if r.name == selector]
            found = max(versions, key=lambda r: r.version) if versions else None
        if found is None:
            raise ValueError(f"unknown reranker {selector}")
        return found

    def describe(self) -> list[RerankerInfo]:
        return [
            RerankerInfo(
                reranker=key,
                name=reranker.name,
                version=reranker.version,
                description=reranker.description,
                configuration=reranker.configuration(),
            )
            for key, reranker in sorted(self._rerankers.items())
        ]


def default_registry(settings: Settings | None = None) -> RerankerRegistry:
    registry = RerankerRegistry()
    registry.register(ProximityReranker())
    if settings is not None:
        for spec in settings.cross_encoder_models:
            registry.register(CrossEncoderReranker(spec, batch_size=settings.embedding_batch_size))
    return registry
