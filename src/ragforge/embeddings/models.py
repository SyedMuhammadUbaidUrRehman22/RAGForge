"""Embedding model interface, the built-in models, and a version-aware registry.

A model's `configuration()` is everything that determines its vectors: provider,
weights (name and immutable revision), dimension, input prefixes, normalization,
and input limit. Its SHA-256 is the model fingerprint, from which the registry
row's `model_id` derives. Any change to it is a new model; stored vectors of the
old one remain valid and addressable.

- `hashing@1`: a dependency-free, deterministic feature-hashing model. It needs
  no download, so tests and CI run the whole pipeline; its vectors capture
  lexical overlap only.
- Sentence Transformers models are declared in settings with a pinned revision
  and load lazily, from the optional `ml` extra, on first use.
"""

import hashlib
import math
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, JsonValue

from ragforge.config import SentenceTransformerSpec, Settings
from ragforge.processing.chunking.tokenizers import DEFAULT_TOKENIZER, Tokenizer

Distance = Literal["cosine", "dot", "euclid"]
DEFAULT_HASHING_DIMENSION = 384


class EmbeddingModel(ABC):
    name: str
    version: int
    provider: ClassVar[str]
    description: ClassVar[str]

    @property
    def model(self) -> str:
        """Registry selector: `name@version`."""

        return f"{self.name}@{self.version}"

    @property
    @abstractmethod
    def model_name(self) -> str: ...

    @property
    def revision(self) -> str | None:
        return None

    @property
    @abstractmethod
    def dimension(self) -> int: ...

    @property
    def distance(self) -> Distance:
        return "cosine"

    @property
    @abstractmethod
    def normalized(self) -> bool:
        """Whether every vector has unit length."""

    @property
    @abstractmethod
    def max_input_tokens(self) -> int | None:
        """Longest input, in the model's own tokens, that is embedded without truncation."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]: ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Input tokens of a document text as the model sees it, prefix included."""

    def parameters(self) -> dict[str, JsonValue]:
        """Model-specific settings that change vectors, such as input prefixes."""

        return {}

    def configuration(self) -> dict[str, JsonValue]:
        return {
            "model": self.model,
            "provider": self.provider,
            "model_name": self.model_name,
            "revision": self.revision,
            "dimension": self.dimension,
            "distance": self.distance,
            "normalized": self.normalized,
            "max_input_tokens": self.max_input_tokens,
            "parameters": self.parameters(),
        }


class HashingEmbedder(EmbeddingModel):
    """`hashing@1`: signed feature hashing of case-folded word unigrams and bigrams.

    Tokens come from `words@1`. Each unigram adds `sqrt(count)` and each bigram half
    that to one signed bucket chosen by BLAKE2b; the vector is then L2-normalized.
    Only correctly rounded IEEE operations are used, in a fixed order, so vectors
    are bit-identical on every platform. Text without tokens cannot occur in a chunk.
    """

    provider = "ragforge"
    description = "Deterministic feature hashing of word unigrams and bigrams; no download"
    BIGRAM_WEIGHT: ClassVar[float] = 0.5
    _PERSON: ClassVar[bytes] = b"ragforge-hash@1"

    def __init__(
        self, dimension: int = DEFAULT_HASHING_DIMENSION, tokenizer: Tokenizer = DEFAULT_TOKENIZER
    ) -> None:
        if not 8 <= dimension <= 4096:
            raise ValueError("hashing dimension must be between 8 and 4096")
        self.name = "hashing"
        self.version = 1
        self._dimension = dimension
        self._tokenizer = tokenizer

    @property
    def model_name(self) -> str:
        return "feature-hashing"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def normalized(self) -> bool:
        return True

    @property
    def max_input_tokens(self) -> int | None:
        return None

    def parameters(self) -> dict[str, JsonValue]:
        return {"tokenizer": self._tokenizer.tokenizer_version, "bigram_weight": self.BIGRAM_WEIGHT}

    def count_tokens(self, text: str) -> int:
        return self._tokenizer.count(text)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        spans = self._tokenizer.tokenize(text)
        tokens = [text[s:e].casefold() for s, e in zip(spans.starts, spans.ends, strict=True)]
        unigrams = Counter(tokens)
        bigrams = Counter(f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False))
        vector = [0.0] * self._dimension
        for prefix, counts, weight in (("u", unigrams, 1.0), ("b", bigrams, self.BIGRAM_WEIGHT)):
            for feature, count in sorted(counts.items()):
                key = int.from_bytes(
                    hashlib.blake2b(
                        f"{prefix}:{feature}".encode(), digest_size=8, person=self._PERSON
                    ).digest()
                )
                sign = -1.0 if key >> 63 else 1.0
                vector[key % self._dimension] += sign * weight * math.sqrt(count)
        length = math.sqrt(sum(value * value for value in vector))
        if length == 0.0:
            return vector
        return [value / length for value in vector]


Loader = Callable[[SentenceTransformerSpec], Any]


def _load_sentence_transformer(spec: SentenceTransformerSpec) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:  # pragma: no cover - depends on the installed extras
        raise RuntimeError(
            "Sentence Transformers models require the `ml` extra: uv sync --extra ml"
        ) from error
    return SentenceTransformer(spec.model_name, revision=spec.revision, device=spec.device)


class SentenceTransformerEmbedder(EmbeddingModel):
    """A pinned Sentence Transformers model, loaded on first use."""

    provider = "sentence-transformers"
    description = "Sentence Transformers model pinned to a repository revision"

    def __init__(
        self,
        spec: SentenceTransformerSpec,
        loader: Loader = _load_sentence_transformer,
        batch_size: int = 32,
    ) -> None:
        self.name = spec.name
        self.version = spec.version
        self.spec = spec
        self._loader = loader
        self._batch_size = batch_size
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self.spec.model_name

    @property
    def revision(self) -> str | None:
        return self.spec.revision

    @property
    def dimension(self) -> int:
        return self.spec.dimension

    @property
    def normalized(self) -> bool:
        return self.spec.normalize

    @property
    def max_input_tokens(self) -> int | None:
        return self.spec.max_input_tokens

    def parameters(self) -> dict[str, JsonValue]:
        return {
            "document_prefix": self.spec.document_prefix,
            "query_prefix": self.spec.query_prefix,
        }

    def _loaded(self) -> Any:
        if self._model is None:
            model = self._loader(self.spec)
            actual = model.get_sentence_embedding_dimension()
            if actual != self.spec.dimension:
                raise RuntimeError(
                    f"{self.model} produces {actual} dimensions; its spec declares "
                    f"{self.spec.dimension}"
                )
            self._model = model
        return self._model

    def count_tokens(self, text: str) -> int:
        encoded = self._loaded().tokenizer(
            self.spec.document_prefix + text, add_special_tokens=True, truncation=False
        )
        return len(encoded["input_ids"])

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._loaded().encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self.spec.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.spec.document_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.spec.query_prefix + text])[0]


class EmbedderInfo(BaseModel):
    model: str
    name: str
    version: int
    provider: str
    model_name: str
    revision: str | None
    dimension: int
    max_input_tokens: int | None
    default: bool
    description: str


class EmbedderRegistry:
    def __init__(self) -> None:
        self._models: dict[str, EmbeddingModel] = {}
        self._default: str | None = None

    def register(self, model: EmbeddingModel, *, default: bool = False) -> None:
        key = model.model
        if key in self._models:
            raise ValueError(f"embedding model {key} is already registered")
        self._models[key] = model
        if default:
            self._default = key

    def set_default(self, selector: str) -> None:
        self._default = self.resolve(selector).model

    def resolve(self, selector: str | None = None) -> EmbeddingModel:
        """Select the default model, `name` (latest version), or `name@version`."""

        if selector is None:
            if self._default is None:
                raise ValueError("no default embedding model is registered")
            return self._models[self._default]
        if "@" in selector:
            model = self._models.get(selector)
        else:
            versions = [m for m in self._models.values() if m.name == selector]
            model = max(versions, key=lambda m: m.version) if versions else None
        if model is None:
            raise ValueError(f"unknown embedding model {selector}")
        return model

    def describe(self) -> list[EmbedderInfo]:
        return [
            EmbedderInfo(
                model=key,
                name=model.name,
                version=model.version,
                provider=model.provider,
                model_name=model.model_name,
                revision=model.revision,
                dimension=model.dimension,
                max_input_tokens=model.max_input_tokens,
                default=key == self._default,
                description=model.description,
            )
            for key, model in sorted(self._models.items())
        ]


def default_registry(settings: Settings | None = None) -> EmbedderRegistry:
    """`hashing@1` plus every Sentence Transformers model declared in settings."""

    registry = EmbedderRegistry()
    registry.register(HashingEmbedder(), default=True)
    if settings is not None:
        for spec in settings.sentence_transformer_models:
            registry.register(
                SentenceTransformerEmbedder(spec, batch_size=settings.embedding_batch_size)
            )
        registry.set_default(settings.default_embedding_model)
    return registry
