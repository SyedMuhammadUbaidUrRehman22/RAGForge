"""Versioned tokenizers that measure chunk sizes.

A tokenizer maps text to token spans: increasing, non-overlapping code-point
ranges that contain no whitespace and together cover every non-whitespace
character. Chunk boundaries fall only between tokens, so every chunk is an exact
slice of the normalized text without surrounding whitespace.

A tokenizer's version must be bumped whenever its spans change for any input:
the version is part of every chunking fingerprint.
"""

import re
from abc import ABC, abstractmethod
from array import array
from dataclasses import dataclass
from typing import ClassVar

# Ideographs and kana have no spaces between words; subword tokenizers emit
# roughly one token per character for them.
_CJK = "぀-ヿ㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f"


@dataclass(frozen=True)
class TokenSpans:
    """Token offsets as compact parallel arrays: token `i` is `text[starts[i]:ends[i]]`."""

    starts: array[int]
    ends: array[int]

    def __len__(self) -> int:
        return len(self.starts)


class Tokenizer(ABC):
    name: ClassVar[str]
    version: ClassVar[int]

    @property
    def tokenizer_version(self) -> str:
        return f"{self.name}@{self.version}"

    @abstractmethod
    def tokenize(self, text: str) -> TokenSpans: ...

    def count(self, text: str) -> int:
        return len(self.tokenize(text))


class WordTokenizer(Tokenizer):
    """`words@1`: a dependency-free, deterministic approximation of subword counts.

    Tokens are runs of word characters (at most `MAX_TOKEN_CHARS`, so long
    identifiers and encoded blobs count as several tokens), single CJK or kana
    characters, and single punctuation or symbol characters. Combining marks that
    Python does not class as word characters become their own tokens, which
    overcounts some scripts; overcounting only makes chunks smaller.
    """

    name = "words"
    version = 1
    MAX_TOKEN_CHARS: ClassVar[int] = 16
    _PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        rf"[{_CJK}]|[^\W{_CJK}]{{1,{MAX_TOKEN_CHARS}}}|[^\w\s]"
    )

    def tokenize(self, text: str) -> TokenSpans:
        starts: array[int] = array("q")
        ends: array[int] = array("q")
        for match in self._PATTERN.finditer(text):
            starts.append(match.start())
            ends.append(match.end())
        return TokenSpans(starts, ends)

    def count(self, text: str) -> int:
        return sum(1 for _ in self._PATTERN.finditer(text))


DEFAULT_TOKENIZER = WordTokenizer()
