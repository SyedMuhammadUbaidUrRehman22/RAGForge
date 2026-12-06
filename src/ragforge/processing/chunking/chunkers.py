"""Chunker interface, the shared packing algorithm, and a version-aware registry.

Every chunker works in token positions. It first cuts the text into units, each
at most `chunk_size` tokens, at boundaries of its preferred levels. It then
packs consecutive units greedily into chunks. A new chunk may start with an
overlap carried from the end of the previous chunk: at most `overlap` tokens, and
never the whole previous chunk, so chunk starts and ends strictly increase and
every chunk adds new text.

- `fixed@1`: units are single tokens; the overlap is exactly `overlap` tokens.
- `sentence@1`: units are sentences; a sentence longer than `chunk_size` is cut
  at line breaks, then spaces, then tokens. The overlap is the longest run of
  trailing whole sentences that fits, else whole lines, else whole words, but it
  never begins at a weaker boundary than the one the previous chunk ended at: a
  chunk that ended a sentence is followed by whole sentences or no overlap.
- `recursive@1`: units are the largest of paragraphs, sentences, lines, words,
  or tokens that fit, so chunks end at the strongest available boundary. The
  overlap follows the sentence rule.

A chunker's version must be bumped whenever its output changes for some input,
including changes to sentence detection; golden-file tests catch unversioned changes.
"""

from abc import ABC, abstractmethod
from array import array
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import ClassVar

from pydantic import BaseModel

from ragforge.processing.chunking.boundaries import Boundaries, Level
from ragforge.processing.chunking.tokenizers import Tokenizer

MIN_CHUNK_SIZE = 8
MAX_CHUNK_SIZE = 8192
DEFAULT_CHUNK_SIZE = 256
DEFAULT_OVERLAP_DIVISOR = 8  # 256 -> 32 and 512 -> 64 tokens


@dataclass(frozen=True)
class ChunkingParameters:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_CHUNK_SIZE // DEFAULT_OVERLAP_DIVISOR

    @classmethod
    def with_defaults(
        cls, chunk_size: int | None = None, overlap: int | None = None
    ) -> "ChunkingParameters":
        """Fill omitted values; the default overlap is an eighth of the chunk size."""

        size = DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
        return cls(size, size // DEFAULT_OVERLAP_DIVISOR if overlap is None else overlap)

    def __post_init__(self) -> None:
        if not MIN_CHUNK_SIZE <= self.chunk_size <= MAX_CHUNK_SIZE:
            raise ValueError(
                f"chunk_size must be between {MIN_CHUNK_SIZE} and {MAX_CHUNK_SIZE} tokens"
            )
        if not 0 <= self.overlap <= self.chunk_size // 2:
            raise ValueError("overlap must be between 0 and half of chunk_size")


@dataclass(frozen=True)
class ChunkSpan:
    """One chunk as a token range [first_token, end_token) and a code-point range."""

    first_token: int
    end_token: int
    start_offset: int
    end_offset: int

    @property
    def token_count(self) -> int:
        return self.end_token - self.first_token


def unit_bounds(
    boundaries: Boundaries, levels: tuple[Level, ...], size: int, split_first: bool
) -> Sequence[int]:
    """Increasing token positions from 0 to n; consecutive positions delimit one unit.

    A range that exceeds `size` (or the whole text, when `split_first`) is cut at
    every boundary of the current level; a level without boundaries in the range
    is skipped. Every unit is at most `size` tokens.
    """

    n = len(boundaries)
    if levels == (Level.TOKEN,):
        return range(n + 1)
    bounds: array[int] = array("q")

    def visit(lo: int, hi: int, depth: int, force: bool) -> None:
        if hi - lo <= size and not force:
            bounds.append(lo)
            return
        level = levels[depth]
        if level is Level.TOKEN:
            bounds.extend(range(lo, hi))
            return
        cuts = boundaries.cuts(level, lo, hi)
        if not cuts:
            visit(lo, hi, depth + 1, False)
            return
        for a, b in pairwise([lo, *cuts, hi]):
            visit(a, b, depth + 1, False)

    visit(0, n, 0, split_first)
    bounds.append(n)
    return bounds


def carry_start(
    boundaries: Boundaries,
    levels: tuple[Level, ...],
    previous_start: int,
    end: int,
    next_end: int,
    size: int,
    overlap: int,
) -> int:
    """Where the chunk after [previous_start, end) begins; `end` means no overlap.

    The carry stays within `overlap` tokens, leaves room for the next unit (which
    ends at `next_end`), and never repeats the whole previous chunk. Levels are
    tried strongest first. Sentence starts (which include paragraph starts) are
    always allowed; a weaker line or space level is used only if the previous
    chunk ended at a boundary no stronger than it. Token-level carries ignore
    structure.
    """

    lowest = max(previous_start + 1, end - overlap, next_end - size)
    if lowest >= end:
        return end
    weakest_allowed = max(boundaries.strongest(end), Level.SENTENCE)
    for level in levels:
        if level is not Level.TOKEN and level > weakest_allowed:
            break
        start = boundaries.first_at_or_after(level, lowest, end)
        if start is not None:
            return start
    return end


def pack(
    bounds: Sequence[int],
    boundaries: Boundaries,
    carry_levels: tuple[Level, ...],
    size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Greedily pack units into token ranges of at most `size` tokens.

    Each range must end after the previous one; a unit longer than `size` would
    break that, so it raises instead of looping.
    """

    n = bounds[-1]
    ranges: list[tuple[int, int]] = []
    start = 0
    while True:
        end = bounds[bisect_right(bounds, start + size) - 1]
        if end <= (ranges[-1][1] if ranges else 0):
            raise RuntimeError(f"no unit fits in {size} tokens at token {start}")
        ranges.append((start, end))
        if end >= n:
            return ranges
        next_end = bounds[bisect_right(bounds, end)]
        start = carry_start(boundaries, carry_levels, start, end, next_end, size, overlap)


class Chunker(ABC):
    name: ClassVar[str]
    version: ClassVar[int]
    description: ClassVar[str]

    @property
    def chunker_version(self) -> str:
        return f"{self.name}@{self.version}"

    def split(
        self, text: str, tokenizer: Tokenizer, parameters: ChunkingParameters
    ) -> list[ChunkSpan]:
        tokens = tokenizer.tokenize(text)
        if not len(tokens):
            return []
        boundaries = Boundaries(text, tokens)
        ranges = self._ranges(boundaries, parameters.chunk_size, parameters.overlap)
        return [ChunkSpan(a, b, tokens.starts[a], tokens.ends[b - 1]) for a, b in ranges]

    @abstractmethod
    def _ranges(self, boundaries: Boundaries, size: int, overlap: int) -> list[tuple[int, int]]:
        """Token ranges of the chunks, in order."""


class UnitPackingChunker(Chunker):
    """A chunker defined by how it cuts units and where an overlap may begin."""

    unit_levels: ClassVar[tuple[Level, ...]]
    split_first: ClassVar[bool]
    carry_levels: ClassVar[tuple[Level, ...]]

    def _ranges(self, boundaries: Boundaries, size: int, overlap: int) -> list[tuple[int, int]]:
        bounds = unit_bounds(boundaries, self.unit_levels, size, self.split_first)
        return pack(bounds, boundaries, self.carry_levels, size, overlap)


class FixedTokenChunker(UnitPackingChunker):
    name = "fixed"
    version = 1
    description = "Windows of exactly chunk_size tokens with exactly overlap tokens shared"
    unit_levels = (Level.TOKEN,)
    split_first = True
    carry_levels = (Level.TOKEN,)


class SentenceChunker(UnitPackingChunker):
    name = "sentence"
    version = 1
    description = "Whole sentences packed up to chunk_size; overlap in whole sentences"
    unit_levels = (Level.SENTENCE, Level.LINE, Level.SPACE, Level.TOKEN)
    split_first = True
    carry_levels = (Level.SENTENCE, Level.LINE, Level.SPACE)


class RecursiveChunker(UnitPackingChunker):
    name = "recursive"
    version = 1
    description = "Largest paragraphs, sentences, lines, or words that fit, packed up to chunk_size"
    unit_levels = (Level.PARAGRAPH, Level.SENTENCE, Level.LINE, Level.SPACE, Level.TOKEN)
    split_first = False
    carry_levels = (Level.SENTENCE, Level.LINE, Level.SPACE)


class ChunkerInfo(BaseModel):
    chunker: str
    name: str
    version: int
    default: bool
    description: str


class ChunkerRegistry:
    def __init__(self) -> None:
        self._chunkers: dict[str, Chunker] = {}
        self._default: str | None = None

    def register(self, chunker: Chunker, *, default: bool = False) -> None:
        key = chunker.chunker_version
        if key in self._chunkers:
            raise ValueError(f"chunker {key} is already registered")
        self._chunkers[key] = chunker
        if default:
            self._default = key

    def resolve(self, selector: str | None = None) -> Chunker:
        """Select the default chunker, `name` (latest version), or `name@version`."""

        if selector is None:
            if self._default is None:
                raise ValueError("no default chunker is registered")
            return self._chunkers[self._default]
        if "@" in selector:
            chunker = self._chunkers.get(selector)
        else:
            versions = [c for c in self._chunkers.values() if c.name == selector]
            chunker = max(versions, key=lambda c: c.version) if versions else None
        if chunker is None:
            raise ValueError(f"unknown chunker {selector}")
        return chunker

    def describe(self) -> list[ChunkerInfo]:
        return [
            ChunkerInfo(
                chunker=key,
                name=chunker.name,
                version=chunker.version,
                default=key == self._default,
                description=chunker.description,
            )
            for key, chunker in sorted(self._chunkers.items())
        ]


def default_registry() -> ChunkerRegistry:
    """Version-one chunkers. Semantic chunking is deferred: see docs/embeddings.md."""

    registry = ChunkerRegistry()
    registry.register(FixedTokenChunker())
    registry.register(SentenceChunker())
    registry.register(RecursiveChunker(), default=True)
    return registry
