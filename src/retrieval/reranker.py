"""
Cross-Encoder Reranker module.

Applies joint attention across query-document pairs to calculate
precise relevance scores for top candidate chunks.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from src.retrieval.fusion import ScoredDocument

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Second-stage reranker utilizing a pretrained Cross-Encoder transformer.

    BI-ENCODER vs CROSS-ENCODER:
    - Bi-encoder: fast vector cosine distance in dense index (~1-5ms).
    - Cross-encoder: full cross-attention over Query + Document tokens.
      Significantly higher precision, higher compute cost.
    - Optimal architecture: Bi-encoder retrieves Top-20, Cross-encoder reranks to Top-5.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_name = model_name
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Lazy-load the cross-encoder model on first inference."""
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading Cross-Encoder model: %s", self.model_name)
            # Explicitly refuse remote-code model repos: loading stands
            # only for plain weight/config files. Passed only when the
            # installed version supports the kwarg.
            kwargs: dict[str, Any] = {}
            if "trust_remote_code" in inspect.signature(CrossEncoder.__init__).parameters:
                kwargs["trust_remote_code"] = False
            self._model = CrossEncoder(self.model_name, **kwargs)
            logger.info("Cross-Encoder model loaded successfully")
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[ScoredDocument],
        top_k: int = 5,
    ) -> list[ScoredDocument]:
        """
        Rerank fused candidates using cross-encoder relevance scoring.

        Args:
            query: The user search query string.
            documents: Fused candidate documents.
            top_k: Number of highest scoring documents to return.

        Returns:
            List of ScoredDocument re-sorted by cross-encoder score.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not documents:
            return []

        pairs = [[query, item.document.content] for item in documents]
        scores = self.model.predict(pairs)

        reranked = [
            ScoredDocument(document=item.document, score=float(score))
            for item, score in zip(documents, scores)
        ]

        # Sort descending by cross-encoder score
        reranked.sort(key=lambda item: (-item.score, item.document.doc_id))
        return reranked[:top_k]
