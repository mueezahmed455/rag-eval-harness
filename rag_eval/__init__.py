"""Minimal offline RAG evaluation harness (Python stdlib only)."""

from __future__ import annotations

from rag_eval.chunking import fixed_char_chunk, fixed_word_chunk, sentence_chunk
from rag_eval.harness import (
    BenchmarkReport,
    EvalCase,
    RetrievalResult,
    Retriever,
    TfidfRetriever,
    evaluate_retriever,
    format_comparison_table,
)
from rag_eval.metrics import (
    citation_faithfulness,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = [
    "BenchmarkReport",
    "EvalCase",
    "RetrievalResult",
    "Retriever",
    "TfidfRetriever",
    "citation_faithfulness",
    "evaluate_retriever",
    "fixed_char_chunk",
    "fixed_word_chunk",
    "format_comparison_table",
    "hit_rate_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "sentence_chunk",
]
