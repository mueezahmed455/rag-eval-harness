# rag-eval-harness

[![CI](https://github.com/mueezahmed455/rag-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/mueezahmed455/rag-eval-harness/actions/workflows/ci.yml)

Minimal, dependency-free Python evaluation harness for comparing RAG chunking strategies and retrieval quality offline.

## Scope Note

This harness intentionally uses **deterministic Python stdlib lexical/TF-IDF retrieval baselines** and a **lexical citation faithfulness baseline** so benchmarks run reproducibly offline with zero external API calls and zero `pip` dependencies. Live `pgvector` stores, neural embedding models, and NLI/LLM judges are out of scope here; implement the `Retriever` protocol (`retrieve(query, k) -> (doc_ids, contexts)`) in `rag_eval/harness.py` to plug them in later.

## Modules

- `rag_eval/chunking.py`: `fixed_char_chunk`, `fixed_word_chunk`, and `sentence_chunk` with overlap and size validation.
- `rag_eval/metrics.py`: exact binary IR metrics (`recall_at_k`, `hit_rate_at_k`, `reciprocal_rank`, `ndcg_at_k`) and lexical `citation_faithfulness`.
- `rag_eval/harness.py`: `EvalCase`, `RetrievalResult`, `BenchmarkReport`, `TfidfRetriever`, `evaluate_retriever`, and `format_comparison_table`.
- `rag_eval/demo.py`: self-contained 8-document mini corpus with 6 fixed QA cases comparing all three chunking strategies side-by-side.
- `tests/test_eval.py`: `unittest` suite covering chunking edge cases, exact IR metric math, faithfulness checks, and deterministic harness runs.

## Usage

```bash
python3 -m unittest discover -v
python3 -m rag_eval.demo
```

Requires Python 3.10+ (standard library only).
