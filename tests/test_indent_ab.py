"""Unit tests for the code-indent A/B runner's model-free surface.

The full A/B run needs model downloads (see evaluation/run_indent_ab.py);
these tests cover argument parsing, per-arm config isolation, and the
comparison-table formatter only.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.run_indent_ab import build_config, format_comparison, parse_thresholds


class TestParseThresholds:
    def test_default_pair(self) -> None:
        assert parse_thresholds("3,4") == (3, 4)

    def test_whitespace_and_dedup_preserve_order(self) -> None:
        assert parse_thresholds(" 4 , 4 ,3 ") == (4, 3)

    def test_single_value(self) -> None:
        assert parse_thresholds("6") == (6,)

    @pytest.mark.parametrize("spec", ["", " ", "3,,4", "0", "-1", "abc", "3.5"])
    def test_invalid_specs_rejected(self, spec: str) -> None:
        with pytest.raises(ValueError):
            parse_thresholds(spec)


class TestBuildConfig:
    def test_threshold_plumbed_to_ingestion(self, tmp_path: Path) -> None:
        config = build_config(3, tmp_path)
        assert config.ingestion.code_min_indent == 3
        # Everything else stays at the production defaults.
        assert config.ingestion.max_chunk_tokens == 512
        assert config.ingestion.code_ceiling_multiplier == 4

    def test_store_paths_isolated_per_threshold(self, tmp_path: Path) -> None:
        a = build_config(3, tmp_path).indexing.vector_store_path
        b = build_config(4, tmp_path).indexing.vector_store_path
        assert a != b
        assert a == tmp_path / "indent-3" / "chroma_data"
        assert b == tmp_path / "indent-4" / "chroma_data"

    def test_bm25_and_manifest_live_inside_arm_dir(self, tmp_path: Path) -> None:
        """Derived artifacts must not leak across arms (same parent rule as pipeline)."""
        pytest.importorskip("chromadb")  # pipeline import needs the full deps
        from src.indexing.pipeline import IndexingPipeline

        pipeline = IndexingPipeline(config=build_config(4, tmp_path))
        assert pipeline.bm25_path.parent == tmp_path / "indent-4"
        assert pipeline.manifest_path.parent == tmp_path / "indent-4"


class TestFormatComparison:
    @staticmethod
    def _metrics(name: str, recall: float, mrr: float, kw: float) -> SimpleNamespace:
        return SimpleNamespace(
            strategy_name=name,
            context_recall=recall,
            mrr=mrr,
            keyword_coverage=kw,
        )

    def test_table_lists_thresholds_and_values(self) -> None:
        results = {
            3: [self._metrics("BM25 Only", 1.0, 0.85, 0.887)],
            4: [self._metrics("BM25 Only", 0.8, 0.7, 0.5)],
        }
        table = format_comparison(results)  # type: ignore[arg-type]
        assert "indent>=3" in table
        assert "indent>=4" in table
        assert "BM25 Only" in table
        assert "1.000/0.850/0.887" in table
        assert "0.800/0.700/0.500" in table

    def test_missing_strategy_renders_na(self) -> None:
        results = {
            3: [self._metrics("BM25 Only", 1.0, 0.85, 0.887)],
            4: [],
        }
        assert "n/a" in format_comparison(results)  # type: ignore[arg-type]

    def test_empty_results_rejected(self) -> None:
        with pytest.raises(ValueError):
            format_comparison({})
