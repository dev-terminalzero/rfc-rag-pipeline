"""Unit tests for the indexing pipeline orchestrator."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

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


class TestIncrementalIndexing:
    """Tests for hash-based incremental indexing."""

    @staticmethod
    def _make_pipeline(tmp_path: Path) -> IndexingPipeline:
        """Create a pipeline with vector_store_path pointing at tmp_path."""
        from dataclasses import replace

        config = PipelineConfig()
        config = replace(
            config,
            indexing=replace(config.indexing, vector_store_path=tmp_path / "chroma"),
        )
        return IndexingPipeline(config=config)

    def test_compute_manifest_hashes_txt_files(self, tmp_path: Path) -> None:
        """Manifest contains SHA-256 hashes for each .txt file."""
        (tmp_path / "rfc1.txt").write_text("hello world", encoding="utf-8")
        (tmp_path / "rfc2.txt").write_text("foo bar", encoding="utf-8")
        (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")

        pipeline = IndexingPipeline()
        manifest = pipeline._compute_manifest(tmp_path)

        assert len(manifest) == 2
        assert "rfc1.txt" in manifest
        assert "rfc2.txt" in manifest
        assert "notes.md" not in manifest
        assert len(manifest["rfc1.txt"]) == 64

    def test_compute_manifest_empty_dir(self, tmp_path: Path) -> None:
        """Empty directory produces empty manifest."""
        pipeline = IndexingPipeline()
        manifest = pipeline._compute_manifest(tmp_path)
        assert manifest == {}

    def test_save_and_load_manifest_roundtrip(self, tmp_path: Path) -> None:
        """Manifest survives save/load roundtrip."""
        pipeline = self._make_pipeline(tmp_path)
        (tmp_path / "chroma").mkdir(parents=True, exist_ok=True)

        original = {"rfc1.txt": "abc123", "rfc2.txt": "def456"}
        pipeline._save_manifest(original)
        loaded = pipeline._load_manifest()

        assert loaded == original

    def test_load_manifest_missing_file(self, tmp_path: Path) -> None:
        """Missing manifest returns empty dict."""
        pipeline = self._make_pipeline(tmp_path)
        assert pipeline._load_manifest() == {}

    @pytest.mark.needs_model_download
    def test_run_skips_when_unchanged(self, tmp_path: Path) -> None:
        """Second run with identical files returns status=unchanged."""
        source = tmp_path / "source"
        source.mkdir()
        (source / "rfc9999.txt").write_text(
            "Title: Test RFC\n\n1. Introduction\n\nTest content.\n",
            encoding="utf-8",
        )

        pipeline = self._make_pipeline(tmp_path)

        result1 = pipeline.run(source)
        assert result1["status"] == "indexed"

        result2 = pipeline.run(source)
        assert result2["status"] == "unchanged"

    def test_skip_loads_bm25_and_reindexes_when_stores_are_missing(self, tmp_path: Path) -> None:
        """A skipped run has a usable BM25 index; a missing store forces re-indexing."""
        source = tmp_path / "source"
        source.mkdir()
        (source / "rfc9999.txt").write_text(
            "Title: Test RFC\n\n1. Introduction\n\nTest content.\n",
            encoding="utf-8",
        )

        def run() -> tuple[IndexingPipeline, dict[str, int | str]]:
            pipeline = self._make_pipeline(tmp_path)
            # Fake 2-dim embeddings: align the configured expectation so
            # the pipeline's dimension guard validates the mock honestly.
            pipeline.config = replace(
                pipeline.config,
                indexing=replace(pipeline.config.indexing, embedding_dimensions=2),
            )
            pipeline.embedder.embed_batch = lambda texts: [[1.0, 0.0] for _ in texts]  # type: ignore[method-assign]
            return pipeline, pipeline.run(source)

        run()
        pipeline, stats = run()
        assert stats["status"] == "unchanged"
        assert stats["bm25_count"] == stats["vector_store_count"] > 0

        pipeline.vector_store.clear()
        assert run()[1]["status"] == "indexed"

        pipeline.bm25_path.unlink()
        assert run()[1]["status"] == "indexed"

    def test_clear_removes_manifest(self, tmp_path: Path) -> None:
        """clear() deletes the manifest file."""
        pipeline = self._make_pipeline(tmp_path)
        (tmp_path / "chroma").mkdir(parents=True, exist_ok=True)

        pipeline._save_manifest({"rfc1.txt": "abc"})
        assert pipeline.manifest_path.exists()

        pipeline.clear()
        assert not pipeline.manifest_path.exists()

    def test_fingerprint_stable_for_same_config(self, tmp_path: Path) -> None:
        """Identical configs produce identical fingerprints (no false invalidation)."""
        a = self._make_pipeline(tmp_path / "a")
        b = self._make_pipeline(tmp_path / "b")
        assert a._config_fingerprint() == b._config_fingerprint()

    def test_fingerprint_changes_with_code_min_indent(self, tmp_path: Path) -> None:
        """Changing only code_min_indent must invalidate the incremental skip.

        Regression: the fingerprint payload omitted code_min_indent (and
        code_ceiling_multiplier), so a config-only threshold change would
        serve a stale index whose chunks were built under the old threshold.
        """
        base = self._make_pipeline(tmp_path)
        changed = IndexingPipeline(
            config=replace(
                base.config,
                ingestion=replace(base.config.ingestion, code_min_indent=3),
            )
        )
        assert base._config_fingerprint() != changed._config_fingerprint()

    def test_fingerprint_changes_with_code_ceiling_multiplier(self, tmp_path: Path) -> None:
        """Changing only code_ceiling_multiplier must invalidate the skip."""
        base = self._make_pipeline(tmp_path)
        changed = IndexingPipeline(
            config=replace(
                base.config,
                ingestion=replace(base.config.ingestion, code_ceiling_multiplier=8),
            )
        )
        assert base._config_fingerprint() != changed._config_fingerprint()
