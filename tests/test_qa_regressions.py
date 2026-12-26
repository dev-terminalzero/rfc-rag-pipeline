"""QA regression tests (2026-12-26 QA pass).

Each test pins a defect found by probing the pre-fix code: stale BM25
state, empty-index crashes, corrupt-BM25 incremental-check crashes,
dead config fields, missing constructor validation, IANA-content
stripping, timer logging gaps, and the eval keyword-boundary bug.
See docs/qa-check-2026-12-26.md.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import pytest

from src.config import (
    GenerationConfig,
    IndexingConfig,
    IngestionConfig,
    PipelineConfig,
    RetrievalConfig,
    normalize_extensions,
)
from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.indexing.pipeline import IndexingPipeline
from src.ingestion.chunker import BlockType, Chunk, RFCStructuralChunker
from src.ingestion.loader import Document, RFCLoader
from src.observability import timer
from src.retrieval.fusion import ReciprocalRankFusion, RetrievedDocument, ScoredDocument
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.reranker import CrossEncoderReranker


def _chunk(chunk_id: str = "a") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="rfc1",
        content="hello tcp world",
        section_number="1",
        section_title="Intro",
        parent_section=None,
        block_type=BlockType.PROSE,
        chunk_index=0,
        total_chunks_in_section=1,
        rfc_number=1,
        rfc_title="T",
        token_count=3,
    )


def _document(raw_text: str) -> Document:
    return Document(
        doc_id="rfc1",
        rfc_number=1,
        title="T",
        authors=["Unknown"],
        date="",
        raw_text=raw_text,
        source_path="rfc1.txt",
    )


class TestBM25Regressions:
    def test_build_index_empty_clears_stale_state(self) -> None:
        index = BM25Index()
        index.build_index([_chunk()])
        assert index.count() == 1
        index.build_index([])
        assert index.count() == 0
        assert index.search("tcp") == []

    def test_load_empty_index_file_is_empty_not_crash(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.json"
        path.write_text('{"doc_ids": [], "doc_map": {}}', encoding="utf-8")
        index = BM25Index()
        index.load(path)  # previously ZeroDivisionError from BM25Okapi([])
        assert index.count() == 0
        assert index.search("tcp") == []

    def test_save_creates_parent_directories(self, tmp_path: Path) -> None:
        index = BM25Index()
        index.build_index([_chunk()])
        target = tmp_path / "nested" / "deeper" / "bm25.json"
        index.save(target)
        assert target.exists()

    def test_search_rejects_non_string_query(self) -> None:
        index = BM25Index()
        index.build_index([_chunk()])
        with pytest.raises(TypeError):
            index.search(None)  # type: ignore[arg-type]


class TestConfigValidation:
    @pytest.mark.parametrize(
        "factory",
        [
            lambda: IngestionConfig(max_chunk_tokens=0),
            lambda: IngestionConfig(max_chunk_tokens=-5),
            lambda: IngestionConfig(max_chunk_tokens=10, chunk_overlap_tokens=10),
            lambda: IngestionConfig(max_chunk_tokens=10, chunk_overlap_tokens=-1),
            lambda: IngestionConfig(supported_extensions=()),
            lambda: IngestionConfig(supported_extensions=("*.txt",)),
            lambda: IndexingConfig(embedding_dimensions=0),
            lambda: IndexingConfig(embedding_model="  "),
            lambda: IndexingConfig(collection_name=""),
            lambda: RetrievalConfig(dense_top_k=0),
            lambda: RetrievalConfig(rrf_smoothing_k=-1),
            lambda: RetrievalConfig(rerank_top_k=True),
            lambda: GenerationConfig(temperature=2.5),
            lambda: GenerationConfig(temperature=-0.1),
            lambda: GenerationConfig(max_tokens=0),
            lambda: GenerationConfig(model=""),
        ],
    )
    def test_invalid_configs_rejected_at_construction(self, factory) -> None:
        with pytest.raises(ValueError):
            factory()

    def test_normalize_extensions_dedupes_and_lowercases(self) -> None:
        assert normalize_extensions(("txt", ".md", "TXT")) == (".txt", ".md")
        with pytest.raises(ValueError):
            normalize_extensions(())
        with pytest.raises(ValueError):
            normalize_extensions((".txt", "*.md"))


class TestChunkerRegressions:
    def test_invalid_chunking_params_rejected(self) -> None:
        with pytest.raises(ValueError):
            RFCStructuralChunker(max_chunk_tokens=0)
        with pytest.raises(ValueError):
            RFCStructuralChunker(max_chunk_tokens=10, chunk_overlap_tokens=10)
        with pytest.raises(ValueError):
            RFCStructuralChunker(max_chunk_tokens=10, chunk_overlap_tokens=-1)

    def test_iana_considerations_section_is_indexed(self) -> None:
        """IANA Considerations is normative content, not boilerplate."""
        doc = _document(
            "1. Introduction\n\nSome intro text here.\n\n"
            "11. IANA Considerations\n\n"
            "This section defines the registry of assigned values for testing.\n"
        )
        chunker = RFCStructuralChunker(strip_boilerplate=True)
        chunks = chunker.chunk(doc)
        assert any("IANA Considerations" in c.content for c in chunks)
        assert any("registry of assigned values" in c.content for c in chunks)


class TestLoaderExtensions:
    def test_supported_extensions_are_honored(self, tmp_path: Path) -> None:
        (tmp_path / "rfc9999.md").write_text(
            "RFC 9999\n\nTitle: Example\n\nBody text follows here.\n", encoding="utf-8"
        )
        assert RFCLoader().load_directory(tmp_path) == []
        docs = RFCLoader(supported_extensions=(".md",)).load_directory(tmp_path)
        assert [d.rfc_number for d in docs] == [9999]


class TestEmbedderValidation:
    @pytest.mark.parametrize(
        "kwargs", [{"batch_size": 0}, {"batch_size": True}, {"model_name": ""}]
    )
    def test_invalid_embedder_args_rejected(self, kwargs) -> None:
        with pytest.raises(ValueError):
            SentenceTransformerEmbedder(**kwargs)


class _EmptyEmbedder:
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return []


class _NoopVectorStore:
    def search(self, **kwargs: object) -> list[object]:
        return []


class TestHybridSearchRegressions:
    def test_embedder_returning_nothing_raises_valueerror(self) -> None:
        engine = HybridSearchEngine(_NoopVectorStore(), BM25Index(), _EmptyEmbedder())  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="no embedding"):
            engine.search("tcp handshake")

    def test_non_string_query_raises_typeerror(self) -> None:
        engine = HybridSearchEngine(_NoopVectorStore(), BM25Index(), _EmptyEmbedder())  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            engine.search(None)  # type: ignore[arg-type]


class TestRerankerAndFusionValidation:
    def test_reranker_rejects_empty_model(self) -> None:
        with pytest.raises(ValueError):
            CrossEncoderReranker(model_name="")

    @pytest.mark.parametrize("bad_k", [0, -1, True, "60"])
    def test_fusion_rejects_invalid_k(self, bad_k) -> None:
        with pytest.raises(ValueError):
            ReciprocalRankFusion(k=bad_k)  # type: ignore[arg-type]


class TestTimerLogsOnException:
    def test_timer_records_elapsed_when_block_raises(self, caplog) -> None:
        with (
            caplog.at_level(logging.INFO, logger="src.observability"),
            pytest.raises(RuntimeError),
            timer("op"),
        ):
            raise RuntimeError("boom")
        assert "op:" in caplog.text


class TestPipelineRegressions:
    @staticmethod
    def _pipeline(tmp_path: Path) -> IndexingPipeline:
        base = PipelineConfig()
        config = replace(
            base,
            indexing=replace(base.indexing, vector_store_path=tmp_path / "chroma"),
        )
        return IndexingPipeline(config)

    def test_corrupt_bm25_existing_index_returns_false(self, tmp_path: Path) -> None:
        """Corrupt BM25 must force re-index, not crash the incremental check."""
        pipeline = self._pipeline(tmp_path)
        pipeline.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        pipeline.bm25_path.write_text("{not json", encoding="utf-8")
        assert pipeline._load_existing_index() is False

    def test_config_fingerprint_tracks_index_affecting_config(self, tmp_path: Path) -> None:
        pipeline = self._pipeline(tmp_path)
        original = pipeline._config_fingerprint()
        assert original == pipeline._config_fingerprint()

        pipeline.config = replace(
            pipeline.config,
            indexing=replace(pipeline.config.indexing, embedding_model="other-model"),
        )
        assert pipeline._config_fingerprint() != original


class TestEvalKeywordBoundary:
    def test_trailing_punctuation_keyword_matches(self) -> None:
        from evaluation.run_eval import RAGEvaluator

        evaluator = RAGEvaluator(None, None, None, None)  # type: ignore[arg-type]
        doc = ScoredDocument(
            RetrievedDocument("d1", "The session ticket. is established", {"rfc_number": 2}),
            1.0,
        )
        metrics = evaluator.evaluate_strategy(
            "test",
            [
                {
                    "question": "q?",
                    "expected_rfc": 1,
                    "expected_sections": ["9"],
                    "keywords": ["ticket."],
                }
            ],
            lambda query: [doc],
        )
        assert metrics.keyword_coverage == 1.0


class TestQuickFixBatch:
    """Quick-fix batch (2026-12-26): warmup, tie-breaks, logging, LLM contract."""

    def test_bm25_ties_broken_by_insertion_order(self) -> None:
        # Two identical "tcp" docs (equal scores) among fillers without the
        # term — needed because BM25 idf goes <= 0 when the term appears in
        # (nearly) every document of a tiny corpus, and search drops
        # non-positive scores.
        fillers = [
            replace(_chunk(cid), content=f"unrelated filler {cid} text") for cid in ("c", "d", "e")
        ]
        index = BM25Index()
        index.build_index([_chunk("a"), _chunk("b"), *fillers])
        results = index.search("tcp", top_k=2)
        assert [r[0] for r in results] == ["a", "b"]

    def test_vector_store_count_logs_warning_on_failure(self, tmp_path: Path, caplog) -> None:
        from src.indexing.vector_store import ChromaVectorStore

        store = ChromaVectorStore(tmp_path / "chroma")

        class _Boom:
            def count(self) -> int:
                raise RuntimeError("connection lost\nFORGED LOG LINE")

        store._collection = _Boom()  # type: ignore[attr-defined]
        with caplog.at_level(logging.WARNING, logger="src.indexing.vector_store"):
            assert store.count() == 0
        assert "returning 0" in caplog.text
        # Exception text is flattened to a single log line (no forgery).
        assert "\n" not in caplog.records[0].getMessage()

    def test_guard_audits_runtimeerror_as_llm_not_configured(self, caplog) -> None:
        from src.security.pipeline_guard import PipelineSecurityGuard

        guard = PipelineSecurityGuard()

        def boom(query: str) -> None:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")

        with caplog.at_level(logging.INFO, logger="src.security.pipeline_guard"):
            result = guard.guard_query("what is tcp?", "user-1", boom)
        assert result["security_flagged"] is True
        # User-facing message stays generic (no config details leak)...
        assert result["answer"] == "An internal error occurred during query processing."
        # ...while the audit trail distinguishes misconfiguration.
        assert "LLM_NOT_CONFIGURED" in caplog.text

    def test_eval_warmup_excludes_first_call_latency(self) -> None:
        import time

        from evaluation.run_eval import RAGEvaluator

        evaluator = RAGEvaluator(None, None, None, None)  # type: ignore[arg-type]
        doc = ScoredDocument(
            RetrievedDocument("d1", "TLS content", {"rfc_number": 8446, "section_number": "1"}),
            1.0,
        )
        calls = {"n": 0}

        def retrieve(query: str) -> list[ScoredDocument]:
            calls["n"] += 1
            if calls["n"] == 1:
                time.sleep(0.05)  # simulate one-time lazy model loading
            return [doc]

        metrics = evaluator.evaluate_strategy(
            "s",
            [
                {
                    "question": "q?",
                    "expected_rfc": 8446,
                    "expected_sections": ["1"],
                    "keywords": ["tls"],
                }
            ],
            retrieve,
        )
        assert calls["n"] == 2  # 1 untimed warmup + 1 measured
        assert metrics.avg_latency_ms < 40  # warmup sleep excluded from the average
        assert metrics.context_recall == 1.0
