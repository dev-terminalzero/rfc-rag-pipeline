"""
Reciprocal Rank Fusion (RRF) algorithm implementation.

Fuses disparate ranked candidate lists (e.g. dense vector search and
sparse BM25 keyword search) without requiring score normalization.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RetrievedDocument:
    """Immutable representation of a document retrieved from any search engine."""

    doc_id: str
    content: str
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class ScoredDocument:
    """Document enriched with its unified fusion/rerank score."""

    document: RetrievedDocument
    score: float


class ReciprocalRankFusion:
    """
    Reciprocal Rank Fusion (Cormack et al., 2009).

    WHY RRF:
    - BM25 produces unbounded scores [0, inf)
    - Cosine similarity produces bounded scores [-1, 1] or distances [0, 2]
    - Standard linear interpolation requires fragile min-max normalization
    - RRF works strictly on ordinal ranks, making it immune to scale distortions
    """

    def __init__(self, k: int = 60) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError(f"RRF smoothing constant k must be a positive integer, got {k!r}")
        self.k = k

    def fuse(
        self,
        ranked_lists: list[list[RetrievedDocument]],
        top_k: int | None = None,
    ) -> list[ScoredDocument]:
        """
        Fuse multiple ordered candidate lists into a unified ranking.

        Args:
            ranked_lists: Lists of documents sorted by descending relevance.
            top_k: Max documents to return (None returns all fused).

        Returns:
            List of ScoredDocument sorted by descending RRF score.
        """
        if top_k is not None and (
            not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer or None")
        if not ranked_lists:
            return []

        rrf_scores: dict[str, float] = defaultdict(float)
        doc_registry: dict[str, RetrievedDocument] = {}

        for ranked_list in ranked_lists:
            for rank, doc in enumerate(ranked_list, start=1):
                rrf_scores[doc.doc_id] += 1.0 / (self.k + rank)
                if doc.doc_id not in doc_registry:
                    doc_registry[doc.doc_id] = doc

        # Sort by score descending, tie-break deterministically by doc_id
        sorted_docs = sorted(
            rrf_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        if top_k is not None:
            sorted_docs = sorted_docs[:top_k]

        return [
            ScoredDocument(document=doc_registry[doc_id], score=score)
            for doc_id, score in sorted_docs
        ]
