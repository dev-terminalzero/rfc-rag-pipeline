"""
Centralized, immutable configuration for the RFC-RAG pipeline.

DESIGN PRINCIPLE: Frozen dataclasses enforce immutability at runtime.
No module can mutate configuration state during pipeline execution.

Each dataclass validates its invariants in ``__post_init__`` so nonsense
values (negative top-k, overlap >= chunk size, out-of-range temperature)
fail at construction time instead of surfacing as cryptic downstream
errors deep inside a pipeline run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


def _require_positive_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _require_nonempty_str(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def normalize_extensions(extensions: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize file extensions to lowercase ``.ext`` form, deduplicated.

    Raises:
        ValueError: If the sequence is empty or any entry is not a plain
            extension (path separators and glob metacharacters are
            rejected because extensions are interpolated into glob
            patterns by the loader/manifest code).
    """
    if not extensions:
        raise ValueError("supported_extensions must be a non-empty sequence of extensions")
    normalized: list[str] = []
    for ext in extensions:
        if not isinstance(ext, str) or not ext.strip():
            raise ValueError(f"supported extension must be a non-empty string, got {ext!r}")
        cleaned = ext.strip().lower()
        if not cleaned.startswith("."):
            cleaned = "." + cleaned
        if len(cleaned) < 2 or any(c in cleaned for c in "/*?[]\\"):
            raise ValueError(f"invalid file extension: {ext!r}")
        if cleaned not in normalized:
            normalized.append(cleaned)
    return tuple(normalized)


@dataclass(frozen=True)
class IngestionConfig:
    """Controls RFC document loading and 5-phase structural chunking."""

    source_dir: Path = Path("data/source")
    supported_extensions: tuple[str, ...] = (".txt",)

    # Chunking token boundaries (approximate: 1 word ~ 1.33 tokens)
    max_chunk_tokens: int = 512
    chunk_overlap_tokens: int = 64

    # Structural filtering flags
    strip_boilerplate: bool = True
    strip_references: bool = False  # Retain normative references for citation grounding
    preserve_code_blocks: bool = True
    # Code/figure sections are preserved whole only up to this multiple of
    # max_chunk_tokens; beyond it they are split like prose. Previously
    # preserve meant *never* split, producing mega-chunks whose embeddings
    # are silently truncated by the model.
    code_ceiling_multiplier: int = 4
    # Minimum leading spaces for a line to count as "code-indented" in the
    # chunker's code-heavy detection. RFC plain-text body indent is 3
    # spaces; the previous threshold of 3 therefore classified ~90% of
    # prose sections as CODE. 4 is the first threshold above body indent
    # (corpus experiment 2026-12-26: thresholds 4 and 5 classify the two
    # bundled RFCs identically; 6 differs marginally).
    code_min_indent: int = 4

    def __post_init__(self) -> None:
        _require_positive_int("max_chunk_tokens", self.max_chunk_tokens)
        if (
            not isinstance(self.chunk_overlap_tokens, int)
            or isinstance(self.chunk_overlap_tokens, bool)
            or not 0 <= self.chunk_overlap_tokens < self.max_chunk_tokens
        ):
            raise ValueError(
                "chunk_overlap_tokens must satisfy 0 <= overlap < max_chunk_tokens, "
                f"got overlap={self.chunk_overlap_tokens!r}, "
                f"max_chunk_tokens={self.max_chunk_tokens!r}"
            )
        _require_positive_int("code_ceiling_multiplier", self.code_ceiling_multiplier)
        _require_positive_int("code_min_indent", self.code_min_indent)
        object.__setattr__(self, "source_dir", Path(self.source_dir))
        object.__setattr__(
            self, "supported_extensions", normalize_extensions(self.supported_extensions)
        )


@dataclass(frozen=True)
class IndexingConfig:
    """Controls bi-encoder embedding and dual-index storage."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Expected embedding dimension of ``embedding_model``. The indexing
    # pipeline validates actual embeddings against this so a model swap
    # (e.g. 384-dim -> 768-dim) fails loudly instead of silently writing
    # a store that later queries cannot read.
    embedding_dimensions: int = 384
    vector_store_path: Path = Path("chroma_data")
    collection_name: str = "rfc_chunks"

    def __post_init__(self) -> None:
        _require_nonempty_str("embedding_model", self.embedding_model)
        _require_positive_int("embedding_dimensions", self.embedding_dimensions)
        _require_nonempty_str("collection_name", self.collection_name)
        object.__setattr__(self, "vector_store_path", Path(self.vector_store_path))


@dataclass(frozen=True)
class RetrievalConfig:
    """Controls first-stage hybrid retrieval, RRF fusion, and cross-encoder reranking."""

    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_top_k: int = 10
    rerank_top_k: int = 5
    rrf_smoothing_k: int = 60
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __post_init__(self) -> None:
        for name in (
            "dense_top_k",
            "sparse_top_k",
            "fusion_top_k",
            "rerank_top_k",
            "rrf_smoothing_k",
        ):
            _require_positive_int(name, getattr(self, name))
        _require_nonempty_str("reranker_model", self.reranker_model)


@dataclass(frozen=True)
class GenerationConfig:
    """Controls LLM generation parameters and system constraints."""

    model: str = "gpt-4o"
    temperature: float = 0.1  # Low temperature for strict factual grounding
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        _require_nonempty_str("model", self.model)
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0.0 <= float(self.temperature) <= 2.0
        ):
            raise ValueError(
                f"temperature must be a number in [0.0, 2.0], got {self.temperature!r}"
            )
        _require_positive_int("max_tokens", self.max_tokens)


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level immutable configuration aggregating all sub-systems."""

    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    indexing: IndexingConfig = field(default_factory=IndexingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
