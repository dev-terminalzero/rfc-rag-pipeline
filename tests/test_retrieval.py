"""Unit tests for retrieval subsystem (RRF mathematical invariants, hybrid search, reranking)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import RetrievalConfig
from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.indexing.vector_store import ChromaVectorStore
from src.ingestion.chunker import BlockType, Chunk
from src.retrieval.fusion import (
    ReciprocalRankFusion,
    RetrievedDocument,
)
from src.retrieval.hybrid_search import HybridSearchEngine


def doc(doc_id: str, content: str = "content") -> RetrievedDocument:
    return RetrievedDocument(doc_id=doc_id, content=content, metadata={})


class TestReciprocalRankFusion:
    def test_rrf_empty_inputs_returns_empty(self) -> None:
        fusion = ReciprocalRankFusion(k=60)
        assert fusion.fuse([]) == []
        assert fusion.fuse([[], []]) == []

    def test_rrf_invalid_k_raises(self) -> None:
        with pytest.raises(ValueError):
            ReciprocalRankFusion(k=0)

    def test_rrf_dual_rank_one_dominance(self) -> None:
        """Invariant: A document ranked #1 in both lists MUST beat a document ranked #1 in only one."""
        fusion = ReciprocalRankFusion(k=60)

        # docA is rank 1 in both systems
        # docB is rank 1 in list 1 only
        # docC is rank 1 in list 2 only
        list_1 = [doc("A"), doc("B")]
        list_2 = [doc("A"), doc("C")]

        fused = fusion.fuse([list_1, list_2])

        assert fused[0].document.doc_id == "A"
        # Score of A = 1/(60+1) + 1/(60+1) = 2/61 ≈ 0.03278
        # Score of B = 1/(60+2) = 1/62 ≈ 0.01613
        assert fused[0].score > fused[1].score

    def test_rrf_top_k_truncation(self) -> None:
        fusion = ReciprocalRankFusion(k=60)
        list_1 = [doc(f"D{i}") for i in range(20)]
        fused = fusion.fuse([list_1], top_k=5)
        assert len(fused) == 5

    def test_rrf_deterministic_tie_breaking(self) -> None:
        """Documents with identical fusion scores must sort deterministically by doc_id."""
        fusion = ReciprocalRankFusion(k=60)
        list_1 = [doc("Z")]
        list_2 = [doc("A")]

        fused = fusion.fuse([list_1, list_2])
        assert len(fused) == 2
        assert fused[0].score == fused[1].score
        assert fused[0].document.doc_id == "A"
        assert fused[1].document.doc_id == "Z"


class TestHybridSearchEngine:
    @pytest.mark.needs_model_download
    def test_hybrid_search_end_to_end(self, tmp_path: Path) -> None:
        # 1. Setup indices with test data
        vector_store = ChromaVectorStore(
            persist_directory=tmp_path / "chroma",
            collection_name="test_retrieval",
        )
        bm25_index = BM25Index()
        embedder = SentenceTransformerEmbedder()

        chunks = [
            Chunk(
                chunk_id="c1",
                doc_id="rfc-8446",
                content="The TLS 1.3 handshake uses (EC)DHE for forward secrecy.",
                section_number="2",
                section_title="Protocol Overview",
                parent_section=None,
                block_type=BlockType.PROSE,
                chunk_index=0,
                total_chunks_in_section=1,
                rfc_number=8446,
                rfc_title="TLS 1.3",
                token_count=10,
            ),
            Chunk(
                chunk_id="c2",
                doc_id="rfc-9110",
                content="HTTP methods GET and HEAD must be safe.",
                section_number="9",
                section_title="Methods",
                parent_section=None,
                block_type=BlockType.PROSE,
                chunk_index=0,
                total_chunks_in_section=1,
                rfc_number=9110,
                rfc_title="HTTP Semantics",
                token_count=8,
            ),
        ]

        embeddings = embedder.embed_batch([c.content for c in chunks])
        vector_store.upsert_chunks(chunks, embeddings)
        bm25_index.build_index(chunks)

        engine = HybridSearchEngine(
            vector_store=vector_store,
            bm25_index=bm25_index,
            embedder=embedder,
            reranker=None,
            config=RetrievalConfig(dense_top_k=5, sparse_top_k=5, fusion_top_k=5, rerank_top_k=2),
        )

        results = engine.search("What is forward secrecy in TLS?")
        assert len(results) >= 1
        assert results[0].document.doc_id == "c1"
        assert "TLS 1.3" in results[0].document.content

    def test_hybrid_search_empty_query_returns_empty(self, tmp_path: Path) -> None:
        vector_store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
        bm25_index = BM25Index()
        embedder = SentenceTransformerEmbedder()
        engine = HybridSearchEngine(vector_store, bm25_index, embedder)

        assert engine.search("") == []
        assert engine.search("   ") == []
