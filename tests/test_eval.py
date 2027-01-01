"""Unit tests for chunking, IR metrics, faithfulness, and evaluation harness."""

from __future__ import annotations

import math
import unittest

from rag_eval.chunking import fixed_char_chunk, fixed_word_chunk, sentence_chunk
from rag_eval.demo import run_demo
from rag_eval.harness import (
    EvalCase,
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


class ChunkingTests(unittest.TestCase):
    def test_fixed_char_chunk_overlap_and_empty(self) -> None:
        self.assertEqual(fixed_char_chunk("   ", 5, 1), [])
        self.assertEqual(
            fixed_char_chunk("abcdefghij", size=4, overlap=2),
            ["abcd", "cdef", "efgh", "ghij"],
        )

    def test_fixed_word_chunk_overlap_and_empty(self) -> None:
        self.assertEqual(fixed_word_chunk("", 3, 1), [])
        self.assertEqual(
            fixed_word_chunk("one two three four five", size=3, overlap=1),
            ["one two three", "three four five"],
        )

    def test_chunk_validation_rejects_invalid_params(self) -> None:
        for fn in (fixed_char_chunk, fixed_word_chunk):
            with self.assertRaises(ValueError):
                fn("hello world", size=0, overlap=0)
            with self.assertRaises(ValueError):
                fn("hello world", size=3, overlap=-1)
            with self.assertRaises(ValueError):
                fn("hello world", size=3, overlap=3)
            with self.assertRaises(ValueError):
                fn("hello world", size=3, overlap=5)

        with self.assertRaises(ValueError):
            sentence_chunk("Hello world.", max_chars=0)

    def test_sentence_chunk_respects_max_chars(self) -> None:
        self.assertEqual(sentence_chunk("  \n ", 50), [])
        text = "First short. Second short. Third sentence is much longer than twenty chars."
        chunks = sentence_chunk(text, max_chars=26)
        self.assertTrue(chunks)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 26)
        self.assertEqual(chunks[0], "First short. Second short.")


class MetricsTests(unittest.TestCase):
    def test_recall_and_hit_rate_exact_values(self) -> None:
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], ["b", "d"], 2), 0.5)
        self.assertAlmostEqual(recall_at_k(["a", "a", "b"], ["a", "b"], 2), 1.0)
        self.assertAlmostEqual(recall_at_k(["x", "y"], ["a"], 2), 0.0)
        self.assertAlmostEqual(recall_at_k(["a"], [], 1), 0.0)

        self.assertAlmostEqual(hit_rate_at_k(["x", "b"], ["b", "d"], 2), 1.0)
        self.assertAlmostEqual(hit_rate_at_k(["x", "b"], ["b", "d"], 1), 0.0)
        self.assertAlmostEqual(hit_rate_at_k(["a"], [], 1), 0.0)

    def test_mrr_exact_values(self) -> None:
        self.assertAlmostEqual(reciprocal_rank(["a", "b"], ["a"]), 1.0)
        self.assertAlmostEqual(reciprocal_rank(["x", "a", "b"], ["b", "a"]), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["x", "x", "b"], ["b"]), 0.5)
        self.assertAlmostEqual(reciprocal_rank(["x", "y"], ["z"]), 0.0)
        self.assertAlmostEqual(reciprocal_rank(["a"], []), 0.0)

    def test_ndcg_exact_values(self) -> None:
        # Rank 2 and 3 relevant out of 2 ideal (ranks 1 and 2)
        expected_dcg = (1.0 / math.log2(3)) + (1.0 / math.log2(4))
        expected_idcg = (1.0 / math.log2(2)) + (1.0 / math.log2(3))
        self.assertAlmostEqual(
            ndcg_at_k(["x", "a", "b"], ["a", "b"], 3),
            expected_dcg / expected_idcg,
        )
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a", "b"], 2), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["x", "y"], ["a"], 2), 0.0)
        self.assertAlmostEqual(ndcg_at_k(["a"], [], 1), 0.0)

    def test_invalid_k_rejected(self) -> None:
        with self.assertRaises(ValueError):
            recall_at_k(["a"], ["a"], 0)
        with self.assertRaises(ValueError):
            hit_rate_at_k(["a"], ["a"], -1)
        with self.assertRaises(ValueError):
            ndcg_at_k(["a"], ["a"], 0)

    def test_citation_faithfulness_grounding_and_numbers(self) -> None:
        ctx = ["Service uptime reached 99.5% with latency under 120 ms."]
        self.assertAlmostEqual(
            citation_faithfulness("Uptime reached 99.5% under 120 ms.", ctx),
            1.0,
        )
        # Wrong number must be penalized
        wrong_num = citation_faithfulness("Uptime reached 99.9% under 120 ms.", ctx)
        self.assertLess(wrong_num, 1.0)
        self.assertAlmostEqual(wrong_num, 5.0 / 6.0)

        # Ungrounded claim penalized
        hallucinated = citation_faithfulness(
            "Uptime reached 99.5% using quantum encryption.", ctx
        )
        self.assertLess(hallucinated, 0.7)

        self.assertEqual(citation_faithfulness("", ctx), 0.0)
        self.assertEqual(citation_faithfulness("Some claim.", []), 0.0)


class HarnessTests(unittest.TestCase):
    def test_evaluate_retriever_validation(self) -> None:
        docs = {"d1": "hello world"}
        retriever = TfidfRetriever(docs, lambda t: sentence_chunk(t, 50))
        with self.assertRaises(ValueError):
            evaluate_retriever("bad", retriever, [], k=1)
        with self.assertRaises(ValueError):
            evaluate_retriever(
                "bad", retriever, [EvalCase("c1", "hello", ("d1",))], k=0
            )
        with self.assertRaises(ValueError):
            format_comparison_table([])

    def test_demo_comparison_is_deterministic(self) -> None:
        first = run_demo(k=3)
        second = run_demo(k=3)
        self.assertEqual(len(first), 3)

        for r1, r2 in zip(first, second):
            self.assertEqual(r1.name, r2.name)
            self.assertEqual(r1.mean_recall_at_k, r2.mean_recall_at_k)
            self.assertEqual(r1.mean_hit_rate_at_k, r2.mean_hit_rate_at_k)
            self.assertEqual(r1.mean_mrr, r2.mean_mrr)
            self.assertEqual(r1.mean_ndcg_at_k, r2.mean_ndcg_at_k)
            self.assertEqual(r1.mean_faithfulness, r2.mean_faithfulness)
            self.assertEqual(
                [res.retrieved_ids for res in r1.results],
                [res.retrieved_ids for res in r2.results],
            )
            self.assertGreaterEqual(r1.p95_latency_ms, 0.0)

        table = format_comparison_table(first)
        self.assertIn("| Strategy | k | Recall@k | Hit@k | MRR | NDCG@k | Faithfulness | p95 (ms) |", table)
        self.assertIn("sentence(max_chars=180)", table)


if __name__ == "__main__":
    unittest.main()
