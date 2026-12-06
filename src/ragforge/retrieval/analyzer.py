"""Versioned text analysis shared by lexical indexing, BM25 queries, and reranking.

`terms@1` keeps the `words@1` tokens that contain a letter or digit (word runs of
at most 16 characters, single CJK characters) and case-folds them. There is no
stemming and no stop-word list; BM25's IDF discounts common terms. An analyzer's
version must be bumped whenever its terms change for any input: it is part of
every lexical index and retrieval fingerprint.
"""

from abc import ABC, abstractmethod
from typing import ClassVar

from ragforge.processing.chunking.tokenizers import DEFAULT_TOKENIZER, Tokenizer


class Analyzer(ABC):
    name: ClassVar[str]
    version: ClassVar[int]

    @property
    def analyzer_version(self) -> str:
        return f"{self.name}@{self.version}"

    @abstractmethod
    def terms(self, text: str) -> list[str]:
        """Terms in text order; a term's position is its index."""


class TermAnalyzer(Analyzer):
    name = "terms"
    version = 1

    def __init__(self, tokenizer: Tokenizer = DEFAULT_TOKENIZER) -> None:
        self._tokenizer = tokenizer

    def terms(self, text: str) -> list[str]:
        spans = self._tokenizer.tokenize(text)
        terms = []
        for start, end in zip(spans.starts, spans.ends, strict=True):
            token = text[start:end]
            if any(character.isalnum() for character in token):
                terms.append(token.casefold())
        return terms


DEFAULT_ANALYZER = TermAnalyzer()
