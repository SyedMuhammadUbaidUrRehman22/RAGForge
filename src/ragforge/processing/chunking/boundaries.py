"""Boundaries between tokens: paragraphs, sentences, lines, and spaces.

Position `k` (0 < k < n) is the gap between token `k - 1` and token `k`. The
document start (0) and end (n) are boundaries of every level and are not stored.
A paragraph boundary is also a sentence and line boundary.

Sentence detection is rule-based and deterministic, so it is versioned by the
chunkers that use it: changing it requires bumping their versions. A sentence
ends after `.`, `!`, `?`, or an ellipsis, plus any closing quotes or brackets,
when whitespace and a character that is not a lowercase letter follow; after
`。`, `！`, or `？` even without whitespace; and at every paragraph break. A
single `.` does not end a sentence after a single letter (initials, "e.g."), a
known abbreviation ("Dr."), or a number that starts a line (list items "3.").
"""

import re
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from enum import IntEnum
from functools import cached_property

from ragforge.processing.chunking.tokenizers import TokenSpans


class Level(IntEnum):
    """Boundary strength, strongest first. TOKEN is every gap between tokens."""

    PARAGRAPH = 0
    SENTENCE = 1
    LINE = 2
    SPACE = 3
    TOKEN = 4


TERMINALS = frozenset(".!?…‼⁇⁈⁉。！？｡")
COMPACT_TERMINALS = frozenset("。！？｡")  # end sentences without a space
CLOSERS = frozenset("\"')]}»”’」』）】〕〉》")
ABBREVIATIONS = frozenset(
    {
        "approx",
        "cf",
        "dept",
        "dr",
        "eq",
        "eqs",
        "fig",
        "figs",
        "jr",
        "mr",
        "mrs",
        "ms",
        "pp",
        "prof",
        "sr",
        "st",
        "vol",
        "vols",
        "vs",
    }
)
_TERMINAL = re.compile("[" + re.escape("".join(sorted(TERMINALS))) + "]")
_NEWLINE = re.compile(r"\n")
_BLANK_LINE = re.compile(r"\n[^\S\n]*\n")


class Boundaries:
    """Boundary positions of one text, computed on first use and queried by range."""

    def __init__(self, text: str, tokens: TokenSpans) -> None:
        self.text = text
        self.tokens = tokens

    @cached_property
    def paragraphs(self) -> array[int]:
        return self._positions(_BLANK_LINE)

    @cached_property
    def lines(self) -> array[int]:
        return self._positions(_NEWLINE)

    @cached_property
    def sentences(self) -> array[int]:
        return array("q", sorted(set(self.paragraphs) | self._sentence_ends()))

    def __len__(self) -> int:
        return len(self.tokens)

    def _token_after(self, offset: int) -> int:
        """Index of the first token starting after a whitespace offset."""

        return bisect_right(self.tokens.starts, offset)

    def _positions(self, pattern: re.Pattern[str]) -> array[int]:
        n = len(self.tokens)
        found: array[int] = array("q")
        for match in pattern.finditer(self.text):
            k = self._token_after(match.start())
            if 0 < k < n and (not found or found[-1] != k):
                found.append(k)
        return found

    def _sentence_ends(self) -> set[int]:
        starts, ends, text = self.tokens.starts, self.tokens.ends, self.text
        n = len(starts)
        found: set[int] = set()
        chain_end = -1
        for match in _TERMINAL.finditer(text):
            first = self._token_after(match.start()) - 1
            if first <= chain_end or first < 0 or starts[first] != match.start():
                continue
            # Extend over adjacent terminals and closers: `?!`, `...`, `."`, `。」`.
            last, terminals = first, 1
            while last + 1 < n and starts[last + 1] == ends[last]:
                following = text[starts[last + 1] : ends[last + 1]]
                if following in TERMINALS:
                    terminals += 1
                elif following not in CLOSERS:
                    break
                last += 1
            chain_end = last
            k = last + 1
            if k < n and self._ends_sentence(first, last, k, terminals):
                found.add(k)
        return found

    def _ends_sentence(self, first: int, last: int, k: int, terminals: int) -> bool:
        starts, ends, text = self.tokens.starts, self.tokens.ends, self.text
        if starts[k] == ends[last]:
            return any(text[starts[i]] in COMPACT_TERMINALS for i in range(first, last + 1))
        if text[starts[k]].islower():
            return False
        if terminals == 1 and text[starts[first]] == "." and first > 0:
            before = first - 1
            if ends[before] == starts[first]:
                word = text[starts[before] : ends[before]]
                if (len(word) == 1 and word.isalpha()) or word.casefold() in ABBREVIATIONS:
                    return False
                if word.isdigit() and (before == 0 or "\n" in self.gap(before)):
                    return False
        return True

    def gap(self, k: int) -> str:
        """Whitespace between token `k - 1` and token `k`."""

        return self.text[self.tokens.ends[k - 1] : self.tokens.starts[k]]

    def _stored(self, level: Level) -> array[int]:
        if level is Level.PARAGRAPH:
            return self.paragraphs
        if level is Level.SENTENCE:
            return self.sentences
        if level is Level.LINE:
            return self.lines
        raise ValueError(f"{level.name} boundaries are computed on demand")

    def is_boundary(self, level: Level, k: int) -> bool:
        if k <= 0 or k >= len(self.tokens) or level is Level.TOKEN:
            return True
        if level is Level.SPACE:
            return self.tokens.starts[k] > self.tokens.ends[k - 1]
        stored = self._stored(level)
        i = bisect_left(stored, k)
        return i < len(stored) and stored[i] == k

    def cuts(self, level: Level, lo: int, hi: int) -> Sequence[int]:
        """Boundary positions strictly inside the token range (lo, hi)."""

        if level is Level.TOKEN:
            return range(lo + 1, hi)
        if level is Level.SPACE:
            starts, ends = self.tokens.starts, self.tokens.ends
            return [k for k in range(lo + 1, hi) if starts[k] > ends[k - 1]]
        stored = self._stored(level)
        return stored[bisect_right(stored, lo) : bisect_left(stored, hi)]

    def first_at_or_after(self, level: Level, lo: int, hi: int) -> int | None:
        """The smallest boundary position `p` with `lo <= p < hi`, if any."""

        if lo >= hi:
            return None
        if lo <= 0 or level is Level.TOKEN:
            return lo
        if level is Level.SPACE:
            starts, ends = self.tokens.starts, self.tokens.ends
            return next((k for k in range(lo, hi) if starts[k] > ends[k - 1]), None)
        stored = self._stored(level)
        i = bisect_left(stored, lo)
        return stored[i] if i < len(stored) and stored[i] < hi else None

    def strongest(self, k: int) -> Level:
        """The strongest level of boundary at position `k`."""

        for level in Level:
            if self.is_boundary(level, k):
                return level
        raise AssertionError("every position is a token boundary")
