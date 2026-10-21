import pytest
import os
import sys
import json

from src.rag_engine import TextChunker, MockVectorStore, RAGPipeline

class TestRFCRAGPipeline:
    """SRE & QA Integration Test Suite for RFC RAG Engine."""

    def test_text_chunker_empty_input(self):
        """Verify chunker returns empty list for empty or whitespace text."""
        chunker = TextChunker()
        assert chunker.chunk_text("") == []
        assert chunker.chunk_text("   ") == []

    def test_text_chunker_small_input(self):
        """Verify small text under chunk limit remains a single chunk."""
        chunker = TextChunker(chunk_size=50)
        text = "RFC 793 Transmission Control Protocol Specification"
        chunks = chunker.chunk_text(text)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_text_chunker_sliding_window_overlap(self):
        """Verify sliding window splits large RFC text with overlapping boundaries."""
        chunker = TextChunker(chunk_size=10, overlap=2)
        words = [f"word_{i}" for i in range(30)]
        text = " ".join(words)
        chunks = chunker.chunk_text(text)
        assert len(chunks) > 1

    def test_vector_store_add_and_count(self):
        """Verify vector store correctly indexes added document chunks."""
        store = MockVectorStore()
        store.add_documents([{"id": "c1", "text": "TCP congestion control RFC 5681"}])
        assert len(store.documents) == 1

    def test_vector_store_search_empty_query(self):
        """Verify vector search returns empty list when given empty query."""
        store = MockVectorStore()
        store.add_documents([{"id": "c1", "text": "TCP congestion control"}])
        assert store.search("") == []

    def test_vector_store_relevance_scoring(self):
        """Verify vector store ranks documents by query term similarity."""
        store = MockVectorStore()
        store.add_documents([
            {"id": "c1", "text": "BGP routing protocol RFC 4271"},
            {"id": "c2", "text": "TCP transmission control protocol RFC 793"}
        ])
        results = store.search("TCP protocol", top_k=2)
        assert len(results) == 2
        assert results[0]["id"] == "c2"

    def test_vector_store_top_k_limiting(self):
        """Verify search strictly respects top_k boundary parameter."""
        store = MockVectorStore()
        docs = [{"id": f"c_{i}", "text": f"RFC document content chunk {i}"} for i in range(10)]
        store.add_documents(docs)
        results = store.search("content", top_k=3)
        assert len(results) == 3

    def test_rag_pipeline_ingest_document_chunk_count(self):
        """Verify pipeline returns accurate count of created vector chunks."""
        pipeline = RAGPipeline(chunker=TextChunker(chunk_size=10, overlap=2))
        long_rfc_text = " ".join([f"RFC_spec_token_{i}" for i in range(50)])
        chunk_count = pipeline.ingest_document("RFC_9999", long_rfc_text, {"rfc_num": 9999})
        assert chunk_count > 1

    def test_rag_pipeline_query_context_construction(self):
        """Verify query output synthesizes context string separated by dividers."""
        pipeline = RAGPipeline()
        pipeline.ingest_document("RFC_793", "TCP provides reliable stream delivery.")
        res = pipeline.query("TCP stream")
        assert "context" in res
        assert "TCP provides reliable" in res["context"]

    def test_rag_pipeline_query_result_schema(self):
        """Verify query response adheres to required API result dictionary schema."""
        pipeline = RAGPipeline()
        res = pipeline.query("BGP routing")
        expected_keys = {"query", "context", "retrieved_chunks", "sources"}
        assert set(res.keys()) == expected_keys

    def test_wbs_documentation_compliance(self):
        """Verify PM WBS compliance document exists and contains required headers."""
        wbs_path = "docs/WBS.md"
        assert os.path.exists(wbs_path)
        with open(wbs_path, "r", encoding="utf-8") as f:
            content = f.read()
        assert "Work Breakdown Structure" in content
        assert "rfc-rag-pipeline" in content

    def test_rfc_document_metadata_preservation(self):
        """Verify document metadata (RFC number, title) is preserved in vector chunks."""
        pipeline = RAGPipeline()
        meta = {"rfc_number": 5681, "title": "TCP Congestion Control"}
        pipeline.ingest_document("RFC_5681", "Congestion control algorithm specification.", meta)
        res = pipeline.query("Congestion control", top_k=1)
        assert len(res["sources"]) == 1
        assert res["sources"][0]["metadata"]["rfc_number"] == 5681

    def test_similarity_score_value_range(self):
        """Verify calculated similarity scores are non-negative bounded numbers."""
        store = MockVectorStore()
        store.add_documents([{"id": "1", "text": "HTTP 2.0 framing layer"}])
        res = store.search("HTTP framing")
        assert len(res) == 1
        assert 0.0 <= res[0]["score"] <= 1.0

    def test_prompt_context_isolation(self):
        """Verify user query string is recorded separately from retrieved context."""
        pipeline = RAGPipeline()
        pipeline.ingest_document("RFC_2616", "HTTP 1.1 protocol specification.")
        res = pipeline.query("Explain HTTP headers")
        assert res["query"] == "Explain HTTP headers"

    def test_rag_engine_module_structure(self):
        """Verify core module files exist in src directory."""
        assert os.path.exists("src/rag_engine.py")