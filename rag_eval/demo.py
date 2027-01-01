"""Self-contained demo comparing three chunking strategies on 6 fixed QA cases."""

from __future__ import annotations

from rag_eval.chunking import fixed_char_chunk, fixed_word_chunk, sentence_chunk
from rag_eval.harness import (
    BenchmarkReport,
    EvalCase,
    TfidfRetriever,
    evaluate_retriever,
    format_comparison_table,
)

CORPUS: dict[str, str] = {
    "doc-chunking": (
        "Document chunking splits long files into passages before indexing. "
        "Fixed character windows can slice mid-word and detach numbers from units. "
        "Sentence-aware packing keeps complete claims together under a character budget. "
        "A common baseline budget is 180 characters per chunk with 30 characters overlap."
    ),
    "doc-retrieval": (
        "Hybrid retrieval combines sparse lexical scoring such as BM25 or TF-IDF with dense vectors. "
        "Lexical matching excels on exact error codes, SKUs, and version numbers like v2.4.1. "
        "Dense embeddings handle paraphrases and synonyms across longer queries. "
        "Reciprocal rank fusion merges both ranked lists without calibrating raw scores."
    ),
    "doc-metrics": (
        "Recall at k measures the fraction of relevant documents found in the top k results. "
        "Mean Reciprocal Rank rewards placing the first relevant hit at rank 1. "
        "Binary NDCG at k applies logarithmic discounting using log2(rank + 1). "
        "Evaluating against an offline golden set catches regressions before shipping."
    ),
    "doc-faithfulness": (
        "Citation faithfulness verifies that answer claims are grounded in retrieved context. "
        "Lexical overlap checks are fast, deterministic, and catch fabricated numbers like 99.9%. "
        "Semantic entailment models are still required to detect subtle negation or paraphrases."
    ),
    "doc-latency": (
        "Online retrieval pipelines track p95 latency alongside recall and NDCG. "
        "Target retrieval budget for interactive chat is typically 120 ms including reranking. "
        "In-memory TF-IDF baselines finish in under 1 ms on small corpora."
    ),
    "doc-caching": (
        "Semantic caching stores normalized query embeddings to reuse frequent answers. "
        "A similarity threshold of 0.92 avoids returning stale responses for distinct intents. "
        "Cache entries carry a 24 hour TTL and invalidate whenever source documents update."
    ),
    "doc-reranking": (
        "Cross-encoder rerankers rescore the top 50 candidate passages down to 5 final contexts. "
        "Jointly attending across query and passage improves precision over bi-encoders alone. "
        "Batching candidates cuts GPU tail latency by 40% during traffic spikes."
    ),
    "doc-eval-ops": (
        "Regression suites pin corpus snapshots, golden queries, and chunker parameters in git. "
        "Every PR runs offline retrieval checks before spending budget on LLM-as-a-judge runs. "
        "Store raw per-case rankings so ranking shifts can be inspected deterministically."
    ),
}

CASES: tuple[EvalCase, ...] = (
    EvalCase(
        case_id="q1",
        query="Why use sentence packing over fixed character chunking?",
        relevant_ids=("doc-chunking",),
        answer="Sentence packing keeps complete claims together under a 180 character budget.",
    ),
    EvalCase(
        case_id="q2",
        query="How does lexical matching complement dense embeddings?",
        relevant_ids=("doc-retrieval",),
        answer="Lexical matching excels on exact error codes and version numbers like v2.4.1.",
    ),
    EvalCase(
        case_id="q3",
        query="How is binary NDCG discounted?",
        relevant_ids=("doc-metrics",),
        answer="Binary NDCG at k applies logarithmic discounting using log2(rank + 1).",
    ),
    EvalCase(
        case_id="q4",
        query="What can lexical faithfulness catch and what does it miss?",
        relevant_ids=("doc-faithfulness",),
        answer="Lexical checks catch fabricated numbers like 99.9% but miss subtle negation.",
    ),
    EvalCase(
        case_id="q5",
        query="What similarity threshold and TTL work for semantic caching?",
        relevant_ids=("doc-caching",),
        answer="Use a 0.92 similarity threshold with a 24 hour TTL.",
    ),
    EvalCase(
        case_id="q6",
        query="How do rerankers and latency budgets interact?",
        relevant_ids=("doc-reranking", "doc-latency"),
        answer="Rerankers cut 50 candidates down to 5 contexts within a 120 ms target budget.",
    ),
)


def run_demo(k: int = 3) -> list[BenchmarkReport]:
    strategies = [
        ("fixed_char(120, overlap=20)", lambda text: fixed_char_chunk(text, 120, 20)),
        ("fixed_word(18, overlap=4)", lambda text: fixed_word_chunk(text, 18, 4)),
        ("sentence(max_chars=180)", lambda text: sentence_chunk(text, 180)),
    ]
    return [
        evaluate_retriever(name, TfidfRetriever(CORPUS, chunker), CASES, k=k)
        for name, chunker in strategies
    ]


def main() -> None:
    reports = run_demo(k=3)
    print("RAG Eval Harness — Offline TF-IDF Chunking Comparison (lexical baselines)\n")
    print(format_comparison_table(reports))


if __name__ == "__main__":
    main()
