"""
RAG Quantitative Evaluation and Benchmark Harness (Hardened).

Runs multi-strategy ablation benchmarks over the golden dataset with:
1. Strict hierarchical section matching (no prefix false positives).
2. Regex word-boundary keyword coverage.
3. MRR (Mean Reciprocal Rank) and Recall@5 calculation.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.indexing.vector_store import ChromaVectorStore
from src.retrieval.fusion import ReciprocalRankFusion, RetrievedDocument, ScoredDocument
from src.retrieval.hybrid_search import HybridSearchEngine
from src.retrieval.reranker import CrossEncoderReranker

# NOTE: no logging.basicConfig at import time — importing this module must
# not reconfigure the host application's logging. Configuration happens in
# __main__ below.
logger = logging.getLogger(__name__)


def is_section_match(item_sec: str, target_sec: str) -> bool:
    """
    Strict section hierarchy check.

    Matches exact section or direct descendant.
    Prevents prefix false positives where target "1" falsely matches "10.2".
    """
    if not item_sec or not target_sec:
        return False
    item = item_sec.strip()
    target = target_sec.strip()
    return item == target or item.startswith(target + ".")


@dataclass(frozen=True)
class StrategyMetrics:
    strategy_name: str
    context_recall: float
    mrr: float
    keyword_coverage: float
    avg_latency_ms: float


class RAGEvaluator:
    """Automated benchmark harness for multi-strategy evaluation."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        bm25_index: BM25Index,
        embedder: SentenceTransformerEmbedder,
        reranker: CrossEncoderReranker,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedder = embedder
        self.reranker = reranker
        self.fusion = ReciprocalRankFusion(k=60)

    def evaluate_strategy(
        self,
        strategy_name: str,
        eval_samples: list[dict[str, Any]],
        retrieve_fn: Callable[[str], list[ScoredDocument]],
    ) -> StrategyMetrics:
        if not eval_samples:
            logger.warning("No evaluation samples provided for %s", strategy_name)
            return StrategyMetrics(strategy_name, 0.0, 0.0, 0.0, 0.0)

        total_recall = 0.0
        total_mrr = 0.0
        total_keyword_cov = 0.0
        latencies: list[float] = []

        # Warmup (untimed): the first retrieval lazily loads the embedder/
        # reranker models and the Chroma client/collection. Without this,
        # one-time loading (seconds) lands in the first sample's latency
        # and skews avg_latency_ms — worst for the first strategy, which
        # made cross-strategy latency comparisons meaningless.
        retrieve_fn(str(eval_samples[0]["question"]))

        for sample in eval_samples:
            query = str(sample["question"])
            exp_rfc = int(sample["expected_rfc"])
            exp_sections = [str(s) for s in sample["expected_sections"]]
            keywords = [str(k) for k in sample["keywords"]]

            start = time.monotonic()
            results: list[ScoredDocument] = retrieve_fn(query)
            latency = (time.monotonic() - start) * 1000
            latencies.append(latency)

            # Metric 1: Recall@5 & MRR with strict hierarchical section matching
            hit_rank = 0
            hit_found = False
            for rank, item in enumerate(results[:5], start=1):
                meta = item.document.metadata
                item_rfc = meta.get("rfc_number")
                item_sec = str(meta.get("section_number", ""))

                if item_rfc == exp_rfc and any(
                    is_section_match(item_sec, sec) for sec in exp_sections
                ):
                    hit_found = True
                    if hit_rank == 0:
                        hit_rank = rank

            if hit_found:
                total_recall += 1.0
                total_mrr += 1.0 / hit_rank

            # Metric 2: Word-boundary keyword coverage across top-3 passages
            combined_content = " ".join(r.document.content for r in results[:3])
            matched_kw = 0
            for kw in keywords:
                # Word-boundary regex to prevent partial substring matches.
                # Lookarounds instead of \b...\b: \b after a trailing
                # non-word character (e.g. keyword "ticket.") never
                # matches, silently zeroing that keyword's coverage.
                pattern = re.compile(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", re.IGNORECASE)
                if pattern.search(combined_content):
                    matched_kw += 1

            total_keyword_cov += matched_kw / max(1, len(keywords))

        n = len(eval_samples)
        return StrategyMetrics(
            strategy_name=strategy_name,
            context_recall=round(total_recall / n, 3),
            mrr=round(total_mrr / n, 3),
            keyword_coverage=round(total_keyword_cov / n, 3),
            avg_latency_ms=round(sum(latencies) / n, 2),
        )

    MAX_EVAL_FILE_BYTES = 5 * 1024 * 1024

    def run_benchmark(self, eval_set_path: Path) -> list[StrategyMetrics]:
        if eval_set_path.stat().st_size > self.MAX_EVAL_FILE_BYTES:
            raise ValueError(
                f"Evaluation file exceeds maximum allowed size of "
                f"{self.MAX_EVAL_FILE_BYTES} bytes: {eval_set_path}"
            )
        with eval_set_path.open(encoding="utf-8") as f:
            eval_samples: list[dict[str, Any]] = json.load(f)
        required = {"question", "expected_rfc", "expected_sections", "keywords"}
        if not isinstance(eval_samples, list) or any(
            not isinstance(s, dict) or not required.issubset(s) for s in eval_samples
        ):
            raise ValueError(
                "Malformed evaluation set: expected a list of samples each "
                f"containing {sorted(required)}"
            )

        logger.info("Loaded %d golden evaluation samples", len(eval_samples))

        strategies: list[tuple[str, Callable[[str], list[ScoredDocument]]]] = [
            ("1. Dense Vector Only", self._retrieve_dense_only),
            ("2. Sparse BM25 Only", self._retrieve_sparse_only),
            ("3. Hybrid (RRF)", self._retrieve_hybrid_rrf),
            ("4. Hybrid + Reranker", self._retrieve_hybrid_rerank),
        ]

        metrics_list: list[StrategyMetrics] = []
        for name, fn in strategies:
            logger.info("Evaluating: %s...", name)
            m = self.evaluate_strategy(name, eval_samples, fn)
            metrics_list.append(m)

        self.print_report(metrics_list)
        return metrics_list

    def _retrieve_dense_only(self, query: str) -> list[ScoredDocument]:
        embeddings = self.embedder.embed_batch([query])
        if not embeddings:
            raise ValueError("Embedder returned no embedding for the query")
        emb = embeddings[0]
        raw = self.vector_store.search(emb, top_k=5)
        return [
            ScoredDocument(document=RetrievedDocument(r[0], r[1], r[2]), score=1.0 - r[3])
            for r in raw
        ]

    def _retrieve_sparse_only(self, query: str) -> list[ScoredDocument]:
        raw = self.bm25_index.search(query, top_k=5)
        return [
            ScoredDocument(document=RetrievedDocument(r[0], r[1], r[2]), score=r[3]) for r in raw
        ]

    def _retrieve_hybrid_rrf(self, query: str) -> list[ScoredDocument]:
        engine = HybridSearchEngine(
            self.vector_store, self.bm25_index, self.embedder, reranker=None
        )
        return engine.search(query, top_k=5)

    def _retrieve_hybrid_rerank(self, query: str) -> list[ScoredDocument]:
        engine = HybridSearchEngine(
            self.vector_store, self.bm25_index, self.embedder, reranker=self.reranker
        )
        return engine.search(query, top_k=5)

    @staticmethod
    def print_report(metrics: list[StrategyMetrics]) -> None:
        col_strat = "STRATEGY"
        col_rec = "RECALL@5"
        col_mrr = "MRR"
        col_kw = "KW COVERAGE"
        col_lat = "LATENCY"

        print("\n" + "=" * 80)
        print(f"{col_strat:<25} | {col_rec:<10} | {col_mrr:<8} | {col_kw:<12} | {col_lat:<10}")
        print("=" * 80)
        for m in metrics:
            print(
                f"{m.strategy_name:<25} | "
                f"{m.context_recall:<10.3f} | "
                f"{m.mrr:<8.3f} | "
                f"{m.keyword_coverage:<12.3f} | "
                f"{m.avg_latency_ms:.1f}ms"
            )
        print("=" * 80 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    vs = ChromaVectorStore(Path("chroma_data"))
    bm = BM25Index()
    bm.load(Path("bm25_index.json"))
    if bm.count() == 0:
        raise SystemExit("BM25 index is missing or empty. Run the indexing pipeline first.")
    emb = SentenceTransformerEmbedder()
    rerank = CrossEncoderReranker()

    evaluator = RAGEvaluator(vs, bm, emb, rerank)
    evaluator.run_benchmark(Path("data/evaluation_set.json"))
