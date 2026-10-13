"""Unit tests for configuration invariants."""

import pytest
from dataclasses import FrozenInstanceError
from pathlib import Path

from src.config import (
    PipelineConfig,
    IngestionConfig,
    IndexingConfig,
    RetrievalConfig,
    GenerationConfig,
)


def test_pipeline_config_default_initialization():
    config = PipelineConfig()
    assert isinstance(config.ingestion, IngestionConfig)
    assert isinstance(config.indexing, IndexingConfig)
    assert isinstance(config.retrieval, RetrievalConfig)
    assert isinstance(config.generation, GenerationConfig)


def test_config_immutability_enforced():
    config = PipelineConfig()
    with pytest.raises(FrozenInstanceError):
        # Mutating a frozen dataclass must raise FrozenInstanceError
        config.ingestion.max_chunk_tokens = 1024  # type: ignore[misc]


def test_retrieval_invariant_bounds():
    config = RetrievalConfig()
    # Invariant: Rerank top-k must not exceed fusion top-k
    assert config.rerank_top_k <= config.fusion_top_k
    # Invariant: Fusion top-k must not exceed first-stage retrieval counts
    assert config.fusion_top_k <= config.dense_top_k
    assert config.fusion_top_k <= config.sparse_top_k
    assert config.rrf_smoothing_k > 0
