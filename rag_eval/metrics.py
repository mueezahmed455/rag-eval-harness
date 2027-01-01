"""Exact binary IR metrics and a lexical citation faithfulness baseline."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence

_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
        "if", "in", "into", "is", "it", "its", "may", "might", "more", "most",
        "no", "not", "of", "on", "or", "our", "should", "such", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "those",
        "to", "was", "were", "will", "with", "would",
    }
)


def _validate_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")


def _unique_top_k(retrieved: Sequence[str], k: int) -> list[str]:
    _validate_k(k)
    return list(dict.fromkeys(retrieved))[:k]


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of relevant IDs present in the unique top-k retrieved IDs.

    Returns 0.0 when relevant is empty.
    """
    top_k = _unique_top_k(retrieved, k)
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in rel_set)
    return hits / len(rel_set)


def hit_rate_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """1.0 if at least one relevant ID appears in the unique top-k, else 0.0."""
    top_k = _unique_top_k(retrieved, k)
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    return 1.0 if any(doc_id in rel_set for doc_id in top_k) else 0.0


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank (1-indexed) of the first relevant ID in retrieved, else 0.0."""
    rel_set = set(relevant)
    if not rel_set:
        return 0.0
    for rank, doc_id in enumerate(dict.fromkeys(retrieved), start=1):
        if doc_id in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Binary NDCG@k using log2(rank + 1) discounting.

    Returns 0.0 when relevant is empty or no hits occur in top-k.
    """
    top_k = _unique_top_k(retrieved, k)
    rel_set = set(relevant)
    if not rel_set:
        return 0.0

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(top_k, start=1)
        if doc_id in rel_set
    )
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _extract_claim_units(text: str) -> set[str]:
    """Extract normalized content words and numeric claims."""
    lowered = text.lower()
    numbers = {n.replace(",", "") for n in _NUMBER_RE.findall(lowered)}
    words = {
        w
        for w in _WORD_RE.findall(lowered)
        if w not in _STOPWORDS and not w.isdigit() and len(w) > 1
    }
    return words | {f"#{n}" for n in numbers}


def citation_faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Fraction of answer content tokens and numeric claims found in contexts.

    shortcut: lexical/numeric token overlap baseline, upgrade to an NLI or LLM
    entailment judge for paraphrase and negation-sensitive grounding.
    """
    answer_units = _extract_claim_units(answer)
    if not answer_units or not contexts:
        return 0.0
    context_units: set[str] = set()
    for ctx in contexts:
        context_units.update(_extract_claim_units(ctx))
    grounded = sum(1 for unit in answer_units if unit in context_units)
    return grounded / len(answer_units)
