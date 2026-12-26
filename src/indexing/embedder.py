"""
Embedding module for dense vector generation.

Wraps sentence-transformers with batching, retry logic, and
pluggable backend support (local models or OpenAI API).
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for pluggable embedding backends."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """
    Local embedding using sentence-transformers library.

    FEATURES:
    - Batched inference for throughput
    - Normalized vectors (unit length) for cosine similarity
    - Progress logging for large batches
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
        normalize: bool = True,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the model on first use."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            # Refuse remote-code model repos explicitly (when supported):
            # a model name from config must only ever load weights/config,
            # never execute code shipped in a model repository.
            kwargs: dict[str, Any] = {}
            if "trust_remote_code" in inspect.signature(SentenceTransformer.__init__).parameters:
                kwargs["trust_remote_code"] = False
            self._model = SentenceTransformer(self.model_name, **kwargs)
            logger.info("Embedding model loaded successfully")
        return self._model

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of text chunks to embed.

        Returns:
            List of embedding vectors (each a list of floats).
        """
        if not texts:
            return []

        logger.debug("Embedding %d texts in batches of %d", len(texts), self.batch_size)

        embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=self.normalize,
            )
            embeddings.extend(batch_embeddings.tolist())

        logger.info(
            "Generated %d embeddings (%d dimensions)",
            len(embeddings),
            len(embeddings[0]) if embeddings else 0,
        )
        return embeddings
