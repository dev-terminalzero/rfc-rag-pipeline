"""Unit tests for indexing module (embedder, vector store, BM25)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.ingestion.chunker import BlockType, Chunk


def make_chunk(chunk_id: str, content: str, rfc_number: int = 8446) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"rfc-{rfc_number}",
        content=content,
        section_number="1",
        section_title="Introduction",
        parent_section=None,
        block_type=BlockType.PROSE,
        chunk_index=0,
        total_chunks_in_section=1,
        rfc_number=rfc_number,
        rfc_title="Test RFC",
        token_count=len(content.split()),
    )


class TestSentenceTransformerEmbedder:
    @pytest.mark.needs_model_download
    def test_embed_batch_returns_correct_dimensions(self) -> None:
        embedder = SentenceTransformerEmbedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            batch_size=2,
        )
        texts = ["Hello world", "Test embedding"]
        embeddings = embedder.embed_batch(texts)
        assert len(embeddings) == 2
        assert len(embeddings[0]) == 384

    def test_embed_batch_empty_returns_empty(self) -> None:
        embedder = SentenceTransformerEmbedder()
        embeddings = embedder.embed_batch([])
        assert embeddings == []

    @pytest.mark.needs_model_download
    def test_embed_batch_normalized_vectors(self) -> None:
        embedder = SentenceTransformerEmbedder(normalize=True)
        texts = ["Test normalization"]
        embeddings = embedder.embed_batch(texts)
        norm = sum(x**2 for x in embeddings[0]) ** 0.5
        assert abs(norm - 1.0) < 0.001


class TestBM25Index:
    def test_build_and_search(self) -> None:
        chunks = [
            make_chunk("c1", "TLS handshake protocol authenticates parties"),
            make_chunk("c2", "HTTP uses request-response model"),
            make_chunk("c3", "TLS encryption provides confidentiality"),
        ]
        index = BM25Index()
        index.build_index(chunks)

        results = index.search("TLS handshake", top_k=2)
        assert len(results) >= 1
        assert results[0][0] == "c1"

    def test_search_empty_index_returns_empty(self) -> None:
        index = BM25Index()
        results = index.search("test query")
        assert results == []

    def test_tokenize_lowercase_and_alphanumeric(self) -> None:
        tokens = BM25Index._tokenize("Hello WORLD! Test123.")
        assert tokens == ["hello", "world", "test123"]

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Test BM25 persistence via pickle."""
        chunks = [make_chunk("c1", "TLS handshake protocol security")]
        index = BM25Index()
        index.build_index(chunks)

        save_path = tmp_path / "bm25.json"
        index.save(save_path)

        # Verify file was created
        assert save_path.exists()
        assert save_path.stat().st_size > 0

        # Load into new instance
        loaded = BM25Index()
        loaded.load(save_path)

        # Verify index was restored
        assert loaded.count() == 1
        assert loaded._bm25 is not None

    def test_clear_index(self) -> None:
        chunks = [make_chunk("c1", "Test content")]
        index = BM25Index()
        index.build_index(chunks)
        assert index.count() == 1

        index.clear()
        assert index.count() == 0
