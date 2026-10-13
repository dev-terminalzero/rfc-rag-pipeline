"""
Centralized, immutable configuration for the RFC-RAG pipeline.

DESIGN PRINCIPLE: Frozen dataclasses enforce immutability at runtime.
No module can mutate configuration state during pipeline execution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class IngestionConfig:
    """Controls RFC document loading and 5-phase structural chunking."""

    source_dir: Path = Path("data/source")
    supported_extensions: tuple[str, ...] = (".txt",)

    # Chunking token boundaries (approximate: 1 word ~ 1.33 tokens)
    max_chunk_tokens: int = 512
    chunk_overlap_tokens: int = 64
    min_chunk_tokens: int = 50

    # Structural filtering flags
    strip_boilerplate: bool = True
    strip_references: bool = False  # Retain normative references for citation grounding
    preserve_code_blocks: bool = True


@dataclass(frozen=True)
class IndexingConfig:
    """Controls bi-encoder embedding and dual-index storage."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimensions: int = 384
    vector_store_path: Path = Path("chroma_data")
    collection_name: str = "rfc_chunks"


@dataclass(frozen=True)
class RetrievalConfig:
    """Controls first-stage hybrid retrieval, RRF fusion, and cross-encoder reranking."""

    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_top_k: int = 10
    rerank_top_k: int = 5
    rrf_smoothing_k: int = 60
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class GenerationConfig:
    """Controls LLM generation parameters and system constraints."""

    model: str = "gpt-4o"
    temperature: float = 0.1  # Low temperature for strict factual grounding
    max_tokens: int = 1024


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level immutable configuration aggregating all sub-systems."""

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
