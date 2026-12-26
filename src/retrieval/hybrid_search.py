"""
Hybrid Search Engine.

Orchestrates bi-encoder dense vector retrieval and BM25 sparse keyword retrieval,
merges them with Reciprocal Rank Fusion (RRF), and applies cross-encoder reranking.
"""

from __future__ import annotations

import logging

from src.config import RetrievalConfig
from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import Embedder
from src.indexing.vector_store import ChromaVectorStore
from src.retrieval.fusion import (
    ReciprocalRankFusion,
    RetrievedDocument,
    ScoredDocument,
)
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


class HybridSearchEngine:
    """
    Production-grade hybrid search orchestrator.

    PIPELINE:
    1. Embed query -> ChromaDB search (Top-K dense)
    2. BM25 keyword search (Top-K sparse)
    3. Reciprocal Rank Fusion (Top-K fused)
    4. Cross-Encoder reranking (Top-K final)
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_index: BM25Index,
        embedder: Embedder,
        reranker: CrossEncoderReranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()
        self.fusion = ReciprocalRankFusion(k=self.config.rrf_smoothing_k)

    def search(
        self,
        query: str,
        rfc_number: int | None = None,
        block_type: str | None = None,
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        """
        Execute multi-stage hybrid retrieval.

        Args:
            query: The user search query.
            rfc_number: Optional metadata filter for specific RFC.
            block_type: Optional metadata filter for block type.
            top_k: Final count of documents to return (defaults to rerank_top_k).

        Returns:
            List of final ranked ScoredDocument objects.
        """
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            return []

        final_k = self.config.rerank_top_k if top_k is None else top_k

        # Stage 1: Dense Retrieval
        query_embeddings = self.embedder.embed_batch([query])
        if not query_embeddings:
            raise ValueError("Embedder returned no embedding for the query")
        dense_raw = self.vector_store.search(
            query_embedding=query_embeddings[0],
            top_k=self.config.dense_top_k,
            rfc_number=rfc_number,
            block_type=block_type,
        )
        dense_docs = [
            RetrievedDocument(doc_id=item[0], content=item[1], metadata=item[2])
            for item in dense_raw
        ]

        # Stage 2: Sparse Retrieval
        sparse_raw = self.bm25_index.search(
            query=query,
            top_k=self.config.sparse_top_k,
        )
        sparse_docs = [
            RetrievedDocument(doc_id=item[0], content=item[1], metadata=item[2])
            for item in sparse_raw
        ]

        # Stage 3: Reciprocal Rank Fusion
        fused = self.fusion.fuse(
            ranked_lists=[dense_docs, sparse_docs],
            top_k=self.config.fusion_top_k,
        )

        # Stage 4: Cross-Encoder Reranking
        if self.reranker is not None and fused:
            return self.reranker.rerank(
                query=query,
                documents=fused,
                top_k=final_k,
            )

        return fused[:final_k]
