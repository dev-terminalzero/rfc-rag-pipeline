"""Unit tests for the indexing pipeline orchestrator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from src.config import PipelineConfig
from src.indexing.pipeline import IndexingPipeline


def make_config(tmp_path: Path) -> PipelineConfig:
    """Build a config pointing indices at a temp directory."""
    base = PipelineConfig()
    return replace(
        base,
        indexing=replace(
            base.indexing,
            vector_store_path=tmp_path / "chroma",
            collection_name="test_collection",
        ),
    )


class TestIndexingPipeline:
    def test_pipeline_initialization(self) -> None:
        """Pipeline initializes with default config."""
        pipeline = IndexingPipeline(PipelineConfig())

        assert pipeline.loader is not None
        assert pipeline.chunker is not None
        assert pipeline.embedder is not None
        assert pipeline.vector_store is not None
        assert pipeline.bm25_index is not None

    def test_pipeline_with_custom_config(self, tmp_path: Path) -> None:
        """Pipeline respects custom configuration."""
        config = make_config(tmp_path)
        pipeline = IndexingPipeline(config)

        assert pipeline.vector_store.persist_directory == tmp_path / "chroma"
        assert pipeline.vector_store.collection_name == "test_collection"

    def test_bm25_path_is_outside_chroma_dir(self, tmp_path: Path) -> None:
        """BM25 pickle must not live inside the Chroma store dir."""
        config = make_config(tmp_path)
        pipeline = IndexingPipeline(config)

        chroma_dir = tmp_path / "chroma"
        assert pipeline.bm25_path.parent != chroma_dir
        assert pipeline.bm25_path.name == "bm25_index.json"

    def test_pipeline_get_stats_empty(self, tmp_path: Path) -> None:
        """Stats expose both counters for empty indices."""
        pipeline = IndexingPipeline(make_config(tmp_path))
        stats = pipeline.get_stats()

        assert "vector_store_count" in stats
        assert "bm25_count" in stats
        assert stats["bm25_count"] == 0

    def test_run_empty_directory_raises(self, tmp_path: Path) -> None:
        """Empty source directory fails fast."""
        empty = tmp_path / "empty"
        empty.mkdir()
        pipeline = IndexingPipeline(make_config(tmp_path))

        import pytest

        with pytest.raises(ValueError):
            pipeline.run(empty)

    def test_pipeline_clear(self, tmp_path: Path) -> None:
        """Clear method resets indices."""
        pipeline = IndexingPipeline(make_config(tmp_path))
        pipeline.clear()

        stats = pipeline.get_stats()
        assert stats["bm25_count"] == 0
