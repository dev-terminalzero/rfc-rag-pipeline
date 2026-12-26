"""Mock-based unit tests for model-backed components (2026-12-26 coverage pass).

The real embedder/reranker/vector-search paths were previously covered
only by the four ``needs_model_download`` tests, so locally (and in any
environment without model downloads) they showed ~39-64% coverage.
These tests inject fake models/collections — no network, no downloads —
pinning batching, lazy-load kwargs (``trust_remote_code=False``),
rerank ordering, Chroma search/filtering, defensive result parsing,
and hybrid orchestration.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.indexing.vector_store import ChromaVectorStore
from src.ingestion.chunker import BlockType, Chunk
from src.retrieval.fusion import RetrievedDocument, ScoredDocument
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.reranker import CrossEncoderReranker


def make_chunk(
    chunk_id: str,
    content: str,
    rfc_number: int = 8446,
    block_type: BlockType = BlockType.PROSE,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=f"rfc-{rfc_number}",
        content=content,
        section_number="1",
        section_title="Introduction",
        parent_section=None,
        block_type=block_type,
        chunk_index=0,
        total_chunks_in_section=1,
        rfc_number=rfc_number,
        rfc_title="Test RFC",
        token_count=len(content.split()),
    )


class _FakeArray:
    """Minimal stand-in for the numpy array returned by ``encode``."""

    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows

    def tolist(self) -> list[list[float]]:
        return self._rows


class TestEmbedderWithFakeModel:
    def test_embed_batch_batches_and_flattens(self) -> None:
        calls: list[tuple[list[str], dict[str, Any]]] = []

        class FakeST:
            def encode(self, batch, **kwargs):
                calls.append((list(batch), kwargs))
                return _FakeArray([[float(len(t)), 1.0] for t in batch])

        embedder = SentenceTransformerEmbedder(batch_size=2, normalize=True)
        embedder._model = FakeST()  # type: ignore[attr-defined]
        result = embedder.embed_batch(["a", "bb", "ccc"])
        assert result == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
        assert [len(batch) for batch, _ in calls] == [2, 1]
        assert all(kw.get("convert_to_numpy") is True for _, kw in calls)
        assert all(kw.get("normalize_embeddings") is True for _, kw in calls)

    def test_empty_input_never_loads_model(self) -> None:
        embedder = SentenceTransformerEmbedder()
        assert embedder.embed_batch([]) == []
        assert embedder._model is None

    def test_lazy_load_passes_trust_remote_code_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[dict[str, Any]] = []

        class FakeST:
            def __init__(self, model_name, trust_remote_code=True):
                created.append({"model_name": model_name, "trust_remote_code": trust_remote_code})

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = FakeST  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = SentenceTransformerEmbedder(model_name="fake/model")
        first = embedder.model
        second = embedder.model
        assert first is second  # cached after first load
        assert created == [{"model_name": "fake/model", "trust_remote_code": False}]

    def test_lazy_load_without_trust_remote_code_support(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[str] = []

        class FakeST:
            def __init__(self, model_name):  # no trust_remote_code param at all
                created.append(model_name)

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.SentenceTransformer = FakeST  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        embedder = SentenceTransformerEmbedder(model_name="fake/old")
        _model = embedder.model  # must construct without the unsupported kwarg
        assert _model is not None
        assert created == ["fake/old"]


def _scored(doc_id: str, content: str) -> ScoredDocument:
    return ScoredDocument(
        RetrievedDocument(doc_id=doc_id, content=content, metadata={"rfc_number": 8446}),
        score=0.0,
    )


class TestRerankerWithFakeModel:
    def test_rerank_orders_by_score_then_doc_id_and_truncates(self) -> None:
        seen_pairs: list[list[str]] = []

        class FakeCE:
            def predict(self, pairs):
                seen_pairs.extend(pairs)
                scores = {"alpha": 0.2, "beta": 0.9, "gamma": 0.9}
                return [scores[p[1]] for p in pairs]

        reranker = CrossEncoderReranker()
        reranker._model = FakeCE()  # type: ignore[attr-defined]
        docs = [_scored("c", "alpha"), _scored("a", "beta"), _scored("b", "gamma")]
        result = reranker.rerank("query", docs, top_k=2)
        # beta/gamma tie at 0.9 -> doc_id order (a before b); alpha cut off.
        assert [r.document.doc_id for r in result] == ["a", "b"]
        assert [r.score for r in result] == [0.9, 0.9]
        assert seen_pairs == [["query", "alpha"], ["query", "beta"], ["query", "gamma"]]

    def test_rerank_empty_documents_short_circuits(self) -> None:
        class ExplodingCE:
            def predict(self, pairs):  # pragma: no cover - must not be called
                raise AssertionError("predict called with no documents")

        reranker = CrossEncoderReranker()
        reranker._model = ExplodingCE()  # type: ignore[attr-defined]
        assert reranker.rerank("query", [], top_k=5) == []

    @pytest.mark.parametrize("bad_top_k", [0, -1, True])
    def test_rerank_rejects_invalid_top_k(self, bad_top_k) -> None:
        reranker = CrossEncoderReranker()
        with pytest.raises(ValueError):
            reranker.rerank("query", [_scored("a", "alpha")], top_k=bad_top_k)

    def test_lazy_load_passes_trust_remote_code_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        created: list[dict[str, Any]] = []

        class FakeCE:
            def __init__(self, model_name, trust_remote_code=True):
                created.append({"model_name": model_name, "trust_remote_code": trust_remote_code})

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.CrossEncoder = FakeCE  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        reranker = CrossEncoderReranker(model_name="fake/reranker")
        _model = reranker.model
        assert _model is not None
        assert created == [{"model_name": "fake/reranker", "trust_remote_code": False}]


class TestChromaVectorStoreSearch:
    def _store_with_chunks(self, tmp_path: Path) -> ChromaVectorStore:
        store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
        chunks = [
            make_chunk("a", "TCP handshake establishes connection", rfc_number=8446),
            make_chunk("b", "HTTP request response exchange", rfc_number=9110),
            make_chunk(
                "c",
                "code sample packet capture",
                rfc_number=8446,
                block_type=BlockType.CODE,
            ),
        ]
        embeddings = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]
        store.upsert_chunks(chunks, embeddings)
        return store

    def test_search_returns_nearest_first(self, tmp_path: Path) -> None:
        store = self._store_with_chunks(tmp_path)
        results = store.search([1.0, 0.0], top_k=1)
        assert [r[0] for r in results] == ["a"]
        assert results[0][3] < 0.05  # cosine distance to identical direction

    def test_search_rfc_number_filter(self, tmp_path: Path) -> None:
        store = self._store_with_chunks(tmp_path)
        results = store.search([0.0, 1.0], top_k=3, rfc_number=9110)
        assert [r[0] for r in results] == ["b"]

    def test_search_block_type_filter(self, tmp_path: Path) -> None:
        store = self._store_with_chunks(tmp_path)
        results = store.search([1.0, 0.0], top_k=3, block_type="code")
        assert [r[0] for r in results] == ["c"]
        assert results[0][2]["block_type"] == "code"

    def test_search_empty_store_returns_empty(self, tmp_path: Path) -> None:
        store = ChromaVectorStore(persist_directory=tmp_path / "empty")
        assert store.search([1.0, 0.0], top_k=3) == []

    @pytest.mark.parametrize("bad_top_k", [0, -2, True])
    def test_search_rejects_invalid_top_k(self, tmp_path: Path, bad_top_k) -> None:
        store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
        with pytest.raises(ValueError):
            store.search([1.0, 0.0], top_k=bad_top_k)

    def test_upsert_empty_is_noop_and_mismatch_raises(self, tmp_path: Path) -> None:
        store = ChromaVectorStore(persist_directory=tmp_path / "chroma")
        store.upsert_chunks([], [])  # warning only, no error
        assert store.count() == 0
        with pytest.raises(ValueError, match="Chunk count"):
            store.upsert_chunks([make_chunk("a", "text")], [])

    def test_search_defensive_parsing_of_short_results(self, tmp_path: Path) -> None:
        store = ChromaVectorStore(persist_directory=tmp_path / "chroma")

        class FakeCollection:
            def query(self, **kwargs):
                return {
                    "ids": [["x", "y"]],
                    "documents": [["only-one"]],
                    "metadatas": [[{"rfc_number": 8446}]],
                    "distances": [[0.25]],
                }

            def count(self) -> int:
                return 2

        store._collection = FakeCollection()  # type: ignore[attr-defined]
        results = store.search([1.0, 0.0], top_k=2)
        assert results[0] == ("x", "only-one", {"rfc_number": 8446}, 0.25)
        # Missing entries are padded, not IndexError.
        assert results[1] == ("y", "", {}, 0.0)

    def test_search_no_ids_returns_empty(self, tmp_path: Path) -> None:
        store = ChromaVectorStore(persist_directory=tmp_path / "chroma")

        class FakeCollection:
            def query(self, **kwargs):
                return {"ids": None}

            def count(self) -> int:
                return 0

        store._collection = FakeCollection()  # type: ignore[attr-defined]
        assert store.search([1.0, 0.0], top_k=2) == []


class _FakeEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.queries.extend(texts)
        return [[1.0, 0.0] for _ in texts]


class _FakeVectorStore:
    def search(self, **kwargs: Any) -> list[tuple[str, str, dict[str, object], float]]:
        return [
            ("v1", "dense tcp handshake result", {"rfc_number": 8446, "section_number": "3"}, 0.1),
            ("v2", "dense fallback result", {"rfc_number": 9110, "section_number": "1"}, 0.9),
        ]


class TestHybridSearchWithFakes:
    def _engine(self, reranker: Any = None) -> tuple[HybridSearchEngine, _FakeEmbedder]:
        bm25 = BM25Index()
        bm25.build_index(
            [
                make_chunk("bm1", "tcp handshake three way sequence"),
                make_chunk("bm2", "unrelated cooking recipe steps"),
                make_chunk("bm3", "another tcp retransmission timer note"),
            ]
        )
        embedder = _FakeEmbedder()
        engine = HybridSearchEngine(
            _FakeVectorStore(),  # type: ignore[arg-type]
            bm25,
            embedder,
            reranker=reranker,
        )
        return engine, embedder

    def test_search_without_reranker_fuses_and_truncates(self) -> None:
        engine, embedder = self._engine()
        results = engine.search("tcp handshake", top_k=2)
        assert embedder.queries == ["tcp handshake"]
        assert 1 <= len(results) <= 2
        assert all(isinstance(r, ScoredDocument) for r in results)

    def test_search_with_reranker_delegates_final_top_k(self) -> None:
        seen: dict[str, Any] = {}

        class FakeReranker:
            def rerank(self, query, documents, top_k):
                seen["query"] = query
                seen["top_k"] = top_k
                seen["n_docs"] = len(documents)
                return documents[:top_k]

        engine, _ = self._engine(reranker=FakeReranker())
        results = engine.search("tcp handshake", top_k=1)
        assert seen == {"query": "tcp handshake", "top_k": 1, "n_docs": seen["n_docs"]}
        assert len(results) == 1

    def test_search_default_top_k_uses_config(self) -> None:
        engine, _ = self._engine()
        results = engine.search("tcp handshake")
        assert len(results) <= engine.config.rerank_top_k

    def test_empty_query_short_circuits(self) -> None:
        engine, embedder = self._engine()
        assert engine.search("   ") == []
        assert embedder.queries == []  # no embedding work for blank queries
