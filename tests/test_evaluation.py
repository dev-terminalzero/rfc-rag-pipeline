"""Unit tests for Evaluation dataset integrity and Benchmark Harness logic."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.run_eval import RAGEvaluator, StrategyMetrics, is_section_match
from src.retrieval.fusion import RetrievedDocument, ScoredDocument


class TestEvaluationSubsystem:
    def test_section_matching_invariants(self) -> None:
        # Exact matches
        assert is_section_match("1", "1") is True
        assert is_section_match("4.1.2", "4.1.2") is True

        # Valid child section matches
        assert is_section_match("1.2", "1") is True
        assert is_section_match("1.2.3", "1.2") is True

        # CRITICAL BUG-PREVENTION: Target "1" must NEVER match section "10" or "10.2"
        assert is_section_match("10", "1") is False
        assert is_section_match("10.2", "1") is False
        assert is_section_match("100.1", "10") is False

        # Edge cases
        assert is_section_match("", "1") is False
        assert is_section_match("1", "") is False

    def test_golden_dataset_schema_valid(self) -> None:
        eval_path = Path("data/evaluation_set.json")
        assert eval_path.exists()

        with open(eval_path, encoding="utf-8") as f:
            samples = json.load(f)

        assert len(samples) >= 5
        required_keys = {
            "id",
            "question",
            "ground_truth",
            "expected_rfc",
            "expected_sections",
            "keywords",
        }
        for s in samples:
            assert required_keys.issubset(s.keys())
            assert isinstance(s["expected_rfc"], int)
            assert len(s["expected_sections"]) >= 1
            assert len(s["keywords"]) >= 3

    def test_metrics_computation_logic(self) -> None:
        eval_sample = [
            {
                "id": "test-1",
                "question": "What is TLS?",
                "ground_truth": "TLS is Transport Layer Security.",
                "expected_rfc": 8446,
                "expected_sections": ["1"],
                "keywords": ["tls", "security"],
            }
        ]

        doc_match = ScoredDocument(
            document=RetrievedDocument(
                doc_id="c1",
                content="Section 1. Introduction to TLS security protocol",
                metadata={"rfc_number": 8446, "section_number": "1.1"},
            ),
            score=0.95,
        )

        evaluator = RAGEvaluator(
            vector_store=None,  # type: ignore[arg-type]
            bm25_index=None,  # type: ignore[arg-type]
            embedder=None,  # type: ignore[arg-type]
            reranker=None,  # type: ignore[arg-type]
        )

        metrics = evaluator.evaluate_strategy(
            strategy_name="Mock Strategy",
            eval_samples=eval_sample,
            retrieve_fn=lambda q: [doc_match],
        )

        assert isinstance(metrics, StrategyMetrics)
        assert metrics.context_recall == 1.0
        assert metrics.mrr == 1.0
        assert metrics.keyword_coverage == 1.0

    def test_empty_samples_returns_zero_metrics(self) -> None:
        evaluator = RAGEvaluator(
            vector_store=None,  # type: ignore[arg-type]
            bm25_index=None,  # type: ignore[arg-type]
            embedder=None,  # type: ignore[arg-type]
            reranker=None,  # type: ignore[arg-type]
        )
        m = evaluator.evaluate_strategy("Empty", [], lambda q: [])
        assert m.context_recall == 0.0
        assert m.avg_latency_ms == 0.0
