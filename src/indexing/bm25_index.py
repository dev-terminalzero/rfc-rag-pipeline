"""
BM25 sparse index for keyword-based retrieval.

BM25 excels at exact term matching (product names, acronyms,
technical identifiers) where embeddings may fail.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class BM25Index:
    """
    BM25Okapi inverted index for keyword search.

    FEATURES:
    - Tokenization with lowercase and punctuation stripping
    - Persistent storage via JSON (no pickle)
    - Fast O(1) document lookup by ID
    """

    _TOKEN_RE = re.compile(r"\b[a-z0-9]+\b")

    def __init__(self) -> None:
        self._bm25: Any = None
        self._doc_ids: list[str] = []
        self._doc_map: dict[str, tuple[str, dict[str, object]]] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Tokenize text: lowercase, keep alphanumerics only."""
        return BM25Index._TOKEN_RE.findall(text.lower())

    def build_index(self, chunks: list[Chunk]) -> None:
        """
        Build BM25 index from chunks.

        Args:
            chunks: List of Chunk objects to index.
        """
        if not chunks:
            logger.warning("No chunks to index for BM25")
            return

        logger.info("Building BM25 index for %d chunks", len(chunks))

        documents: list[list[str]] = []
        self._doc_ids = []
        self._doc_map = {}

        for chunk in chunks:
            tokens = self._tokenize(chunk.content)
            documents.append(tokens)
            self._doc_ids.append(chunk.chunk_id)
            self._doc_map[chunk.chunk_id] = (
                chunk.content,
                {
                    "rfc_number": chunk.rfc_number,
                    "section_number": chunk.section_number,
                    "block_type": chunk.block_type.value,
                },
            )

        self._bm25 = BM25Okapi(documents)
        logger.info(
            "BM25 index built: %d documents, %d unique tokens",
            len(documents),
            len(self._bm25.idf) if hasattr(self._bm25, "idf") else 0,
        )

    def search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[tuple[str, str, dict[str, object], float]]:
        """
        Search the BM25 index.

        Args:
            query: Search query string.
            top_k: Number of results to return.

        Returns:
            List of (chunk_id, content, metadata, score) tuples.
        """
        if self._bm25 is None:
            logger.warning("BM25 index not built")
            return []

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # Get top-k indices by score
        top_indices = scores.argsort()[-top_k:][::-1]

        results: list[tuple[str, str, dict[str, object], float]] = []
        for idx in top_indices:
            if scores[idx] > 0:
                doc_id = self._doc_ids[idx]
                content, metadata = self._doc_map[doc_id]
                results.append((doc_id, content, metadata, float(scores[idx])))

        return results

    def save(self, path: Path) -> None:
        """Persist BM25 index to disk as JSON (no pickle)."""
        data = {
            "doc_ids": self._doc_ids,
            "doc_map": {k: [v[0], v[1]] for k, v in self._doc_map.items()},
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        logger.info("BM25 index saved to %s", path)

    def load(self, path: Path) -> None:
        """Load BM25 index from disk (JSON, rebuilds BM25Okapi)."""
        if not path.exists():
            logger.warning("BM25 index file not found: %s", path)
            return

        raw = json.loads(path.read_text(encoding="utf-8"))
        self._doc_ids = raw["doc_ids"]
        self._doc_map = {k: (v[0], v[1]) for k, v in raw["doc_map"].items()}

        # Rebuild BM25 from stored content (tokenization is deterministic)
        tokenized = [self._tokenize(self._doc_map[d][0]) for d in self._doc_ids]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index loaded: %d documents", len(self._doc_ids))

    def count(self) -> int:
        """Return number of documents in the index."""
        return len(self._doc_ids)

    def clear(self) -> None:
        """Clear the index."""
        self._bm25 = None
        self._doc_ids = []
        self._doc_map = {}
        logger.info("BM25 index cleared")
