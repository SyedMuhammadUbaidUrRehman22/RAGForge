"""Binary-relevance ranking metrics at a cutoff K.

Each function takes the relevance of a ranking, best first, and the number of
relevant items that exist (for recall and the ideal nDCG ranking).
"""

import math
from collections.abc import Sequence


def precision_at_k(relevant: Sequence[bool], k: int) -> float:
    return sum(relevant[:k]) / k


def recall_at_k(relevant: Sequence[bool], total: int, k: int) -> float:
    return sum(relevant[:k]) / total if total else 0.0


def reciprocal_rank(relevant: Sequence[bool], k: int) -> float:
    """`1 / rank` of the first relevant item within the top k, else 0."""

    for rank, hit in enumerate(relevant[:k], start=1):
        if hit:
            return 1 / rank
    return 0.0


def ndcg_at_k(relevant: Sequence[bool], total: int, k: int) -> float:
    dcg = math.fsum(1 / math.log2(rank + 1) for rank, hit in enumerate(relevant[:k], 1) if hit)
    ideal = math.fsum(1 / math.log2(rank + 1) for rank in range(1, min(k, total) + 1))
    return dcg / ideal if ideal else 0.0
