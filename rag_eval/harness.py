"""Evaluation harness, TF-IDF baseline retriever, and Markdown reporting."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from rag_eval.metrics import (
    citation_faithfulness,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Retriever(Protocol):
    """Pluggable retriever interface (swap in pgvector or neural adapters)."""

    def retrieve(self, query: str, k: int) -> tuple[list[str], list[str]]:
        """Return (doc_ids, contexts) ordered from most to least relevant."""
        ...


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    relevant_ids: tuple[str, ...]
    answer: str = ""


@dataclass(frozen=True)
class RetrievalResult:
    case_id: str
    retrieved_ids: tuple[str, ...]
    contexts: tuple[str, ...]
    latency_ms: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr: float
    ndcg_at_k: float
    faithfulness: float | None = None


@dataclass(frozen=True)
class BenchmarkReport:
    name: str
    k: int
    num_cases: int
    mean_recall_at_k: float
    mean_hit_rate_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    mean_faithfulness: float | None
    p95_latency_ms: float
    results: tuple[RetrievalResult, ...]


class TfidfRetriever:
    """Deterministic stdlib TF-IDF cosine retriever over chunked documents.

    Ranks chunks by cosine similarity and returns up to k unique document IDs
    (paired with each document's highest-scoring chunk) so chunking strategies
    remain directly comparable on document-level IR metrics.
    """

    def __init__(
        self,
        documents: dict[str, str],
        chunker: Callable[[str], list[str]],
    ) -> None:
        self._chunks: list[tuple[str, int, str]] = []
        chunk_tokens: list[list[str]] = []
        doc_freq: Counter[str] = Counter()

        for doc_id in sorted(documents):
            for idx, chunk in enumerate(chunker(documents[doc_id])):
                tokens = _tokenize(chunk)
                if not tokens:
                    continue
                self._chunks.append((doc_id, idx, chunk))
                chunk_tokens.append(tokens)
                doc_freq.update(set(tokens))

        num_chunks = len(self._chunks)
        self._idf = {
            term: math.log((1 + num_chunks) / (1 + df)) + 1.0
            for term, df in doc_freq.items()
        }
        self._vectors: list[dict[str, float]] = []
        self._norms: list[float] = []
        for tokens in chunk_tokens:
            vec = self._tfidf(tokens)
            self._vectors.append(vec)
            self._norms.append(math.sqrt(sum(v * v for v in vec.values())))

    @property
    def num_chunks(self) -> int:
        return len(self._chunks)

    def _tfidf(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {
            term: (1.0 + math.log(count)) * self._idf[term]
            for term, count in counts.items()
            if term in self._idf
        }

    def retrieve(self, query: str, k: int) -> tuple[list[str], list[str]]:
        if k <= 0:
            raise ValueError(f"k must be > 0, got {k}")
        q_vec = self._tfidf(_tokenize(query))
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return [], []

        scored: list[tuple[float, str, int, str]] = []
        for (doc_id, idx, text), vec, norm in zip(
            self._chunks, self._vectors, self._norms
        ):
            if norm == 0.0:
                continue
            dot = sum(val * vec.get(term, 0.0) for term, val in q_vec.items())
            if dot > 0.0:
                scored.append((dot / (q_norm * norm), doc_id, idx, text))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        doc_ids: list[str] = []
        contexts: list[str] = []
        seen: set[str] = set()
        for _, doc_id, _, text in scored:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc_ids.append(doc_id)
            contexts.append(text)
            if len(doc_ids) >= k:
                break
        return doc_ids, contexts


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def evaluate_retriever(
    name: str,
    retriever: Retriever,
    cases: Sequence[EvalCase],
    k: int = 3,
) -> BenchmarkReport:
    """Run eval cases against a retriever and return macro IR metrics + p95 latency."""
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    if not cases:
        raise ValueError("cases must be non-empty")

    results: list[RetrievalResult] = []
    for case in cases:
        start = time.perf_counter()
        retrieved_ids, contexts = retriever.retrieve(case.query, k)
        latency_ms = (time.perf_counter() - start) * 1000.0

        faith = (
            citation_faithfulness(case.answer, contexts) if case.answer else None
        )
        results.append(
            RetrievalResult(
                case_id=case.case_id,
                retrieved_ids=tuple(retrieved_ids),
                contexts=tuple(contexts),
                latency_ms=latency_ms,
                recall_at_k=recall_at_k(retrieved_ids, case.relevant_ids, k),
                hit_rate_at_k=hit_rate_at_k(retrieved_ids, case.relevant_ids, k),
                mrr=reciprocal_rank(retrieved_ids, case.relevant_ids),
                ndcg_at_k=ndcg_at_k(retrieved_ids, case.relevant_ids, k),
                faithfulness=faith,
            )
        )

    n = len(results)
    faith_scores = [r.faithfulness for r in results if r.faithfulness is not None]
    mean_faith = sum(faith_scores) / len(faith_scores) if faith_scores else None

    return BenchmarkReport(
        name=name,
        k=k,
        num_cases=n,
        mean_recall_at_k=sum(r.recall_at_k for r in results) / n,
        mean_hit_rate_at_k=sum(r.hit_rate_at_k for r in results) / n,
        mean_mrr=sum(r.mrr for r in results) / n,
        mean_ndcg_at_k=sum(r.ndcg_at_k for r in results) / n,
        mean_faithfulness=mean_faith,
        p95_latency_ms=_p95([r.latency_ms for r in results]),
        results=tuple(results),
    )


def format_comparison_table(reports: Sequence[BenchmarkReport]) -> str:
    """Format benchmark reports as a Markdown comparison table."""
    if not reports:
        raise ValueError("reports must be non-empty")

    header = (
        "| Strategy | k | Recall@k | Hit@k | MRR | NDCG@k | Faithfulness | p95 (ms) |"
    )
    divider = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    rows = [header, divider]
    for r in reports:
        faith = f"{r.mean_faithfulness:.3f}" if r.mean_faithfulness is not None else "n/a"
        rows.append(
            f"| {r.name} | {r.k} | {r.mean_recall_at_k:.3f} | "
            f"{r.mean_hit_rate_at_k:.3f} | {r.mean_mrr:.3f} | "
            f"{r.mean_ndcg_at_k:.3f} | {faith} | {r.p95_latency_ms:.3f} |"
        )
    return "\n".join(rows)
