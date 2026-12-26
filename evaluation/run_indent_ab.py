"""
A/B evaluation for the chunker code-indent threshold (``code_min_indent``).

Rebuilds the index from scratch at each requested threshold (in isolated
per-threshold directories, so the pipeline's incremental-index skip can
never leak chunks across arms) and runs the full evaluation harness
(dense/BM25/hybrid/rerank strategies) against the golden set each time,
then prints a side-by-side comparison table.

Usage (downloads the embedding + reranker models on first run)::

    python -m evaluation.run_indent_ab                       # thresholds 3 vs 4
    python -m evaluation.run_indent_ab --thresholds 3,4,6
    python -m evaluation.run_indent_ab --work-dir /tmp/indent_ab

Notes:
- ``data/evaluation_set.json`` currently has only 5 samples, so differences
  are indicative, not conclusive (Recall@5 moves in 0.2 steps).
- Logging is configured only under ``__main__`` (same rule as run_eval.py:
  importing this module must not reconfigure the host application's logging).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from src.config import IndexingConfig, IngestionConfig, PipelineConfig

if TYPE_CHECKING:  # pragma: no cover - typing only; runtime imports are lazy
    from collections.abc import Sequence

    from evaluation.run_eval import StrategyMetrics

logger = logging.getLogger(__name__)


def parse_thresholds(spec: str) -> tuple[int, ...]:
    """Parse a comma-separated threshold spec like ``"3,4,6"``.

    Values must be positive integers (the same constraint
    ``IngestionConfig`` enforces on ``code_min_indent``); duplicates are
    dropped keeping first-seen order.
    """
    thresholds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty threshold in spec {spec!r}")
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"threshold {part!r} is not an integer") from None
        if value < 1:
            raise ValueError(f"threshold must be a positive integer, got {value}")
        if value not in thresholds:
            thresholds.append(value)
    if not thresholds:
        raise ValueError("at least one threshold is required")
    return tuple(thresholds)


def build_config(threshold: int, work_dir: Path) -> PipelineConfig:
    """Pipeline config for one A/B arm, isolated under ``work_dir``.

    The vector-store path (and therefore the BM25 index and manifest,
    which live beside it) is unique per threshold, so each arm is built
    from scratch and arms cannot contaminate each other.
    """
    return PipelineConfig(
        ingestion=IngestionConfig(code_min_indent=threshold),
        indexing=IndexingConfig(vector_store_path=work_dir / f"indent-{threshold}" / "chroma_data"),
    )


def format_comparison(results: dict[int, Sequence[StrategyMetrics]]) -> str:
    """Side-by-side Recall@5 / MRR / keyword-coverage table by threshold."""
    if not results:
        raise ValueError("results must contain at least one threshold")
    thresholds = sorted(results)
    names = [m.strategy_name for m in results[thresholds[0]]]
    header = "STRATEGY".ljust(24) + "".join(
        f" | indent>={t} R@5/MRR/KW".ljust(26) for t in thresholds
    )
    lines = [header, "=" * len(header)]
    by_name: dict[int, dict[str, StrategyMetrics]] = {
        t: {m.strategy_name: m for m in results[t]} for t in thresholds
    }
    for name in names:
        row = name.ljust(24)
        for t in thresholds:
            m = by_name[t].get(name)
            cell = (
                "n/a"
                if m is None
                else f"{m.context_recall:.3f}/{m.mrr:.3f}/{m.keyword_coverage:.3f}"
            )
            row += " | " + cell.ljust(24)
        lines.append(row)
    return "\n".join(lines)


def run_ab(
    thresholds: Sequence[int],
    source_dir: Path,
    eval_set_path: Path,
    work_dir: Path,
) -> dict[int, list[StrategyMetrics]]:
    """Index and evaluate once per threshold; models are loaded once.

    Heavy imports (ChromaDB, sentence-transformers, the evaluation
    harness that pulls them in) are deferred to this function so that
    ``--help`` and the unit tests work without model downloads.
    """
    from evaluation.run_eval import RAGEvaluator
    from src.indexing.embedder import SentenceTransformerEmbedder
    from src.indexing.pipeline import IndexingPipeline
    from src.retrieval.reranker import CrossEncoderReranker

    base = PipelineConfig()
    embedder = SentenceTransformerEmbedder(
        model_name=base.indexing.embedding_model,
        batch_size=32,
        normalize=True,
    )
    reranker = CrossEncoderReranker(model_name=base.retrieval.reranker_model)

    results: dict[int, list[StrategyMetrics]] = {}
    for threshold in thresholds:
        config = build_config(int(threshold), work_dir)
        pipeline = IndexingPipeline(config)
        # Share the already-loaded embedder: the pipeline constructs its
        # own internally, which would reload the model on every arm.
        pipeline.embedder = embedder
        stats = pipeline.run(source_dir)
        logger.info("indent>=%s indexing: %s", threshold, stats)
        evaluator = RAGEvaluator(
            vector_store=pipeline.vector_store,
            bm25_index=pipeline.bm25_index,
            embedder=embedder,
            reranker=reranker,
        )
        results[int(threshold)] = evaluator.run_benchmark(eval_set_path)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A/B the chunker code_min_indent threshold with the eval harness"
    )
    parser.add_argument(
        "--thresholds",
        default="3,4",
        help="comma-separated code_min_indent values (default: 3,4)",
    )
    parser.add_argument("--source-dir", type=Path, default=Path("data/source"))
    parser.add_argument("--eval-set", type=Path, default=Path("data/evaluation_set.json"))
    parser.add_argument("--work-dir", type=Path, default=Path("indent_ab_work"))
    args = parser.parse_args(argv)

    try:
        thresholds = parse_thresholds(args.thresholds)
    except ValueError as exc:
        parser.error(str(exc))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    results = run_ab(thresholds, args.source_dir, args.eval_set, args.work_dir)
    print(format_comparison(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
