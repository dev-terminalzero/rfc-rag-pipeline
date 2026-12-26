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

    # Generous ceiling (real indices for the bundled RFCs are a few MB);
    # prevents a planted multi-GB JSON from exhausting memory on load.
    MAX_INDEX_SIZE_BYTES = 100 * 1024 * 1024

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
            # Reset prior state: silently keeping the previous index made
            # build_index([]) a no-op that left stale documents searchable
            # (and persistable via save()).
            logger.warning("No chunks to index for BM25; clearing existing index")
            self.clear()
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
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            # top_k=0/-N would slice argsort() into "return everything"
            # (arr[-0:] is arr[0:]), leaking the full index.
            raise ValueError("top_k must be a positive integer")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if self._bm25 is None:
            logger.warning("BM25 index not built")
            return []

        query_tokens = self._tokenize(query)
        scores = self._bm25.get_scores(query_tokens)

        # Rank by score descending; ties broken by insertion (doc) order.
        # The previous `argsort()[-top_k:][::-1]` used numpy's unstable
        # quicksort and reversed tie order, so equal-scoring documents
        # ranked inconsistently with their index order.
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))

        results: list[tuple[str, str, dict[str, object], float]] = []
        for idx in order[:top_k]:
            if scores[idx] > 0:
                doc_id = self._doc_ids[idx]
                content, metadata = self._doc_map[doc_id]
                results.append((doc_id, content, metadata, float(scores[idx])))

        return results

    def save(self, path: Path) -> None:
        """Persist BM25 index to disk as JSON (no pickle)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "doc_ids": self._doc_ids,
            "doc_map": {k: [v[0], v[1]] for k, v in self._doc_map.items()},
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        logger.info("BM25 index saved to %s", path)

    def load(self, path: Path) -> None:
        """Load BM25 index from disk (JSON, rebuilds BM25Okapi).

        Raises:
            ValueError: If the file is oversized, is not valid JSON, or
                does not match the expected schema. Corrupt input fails
                closed with a clear error instead of a raw
                KeyError/TypeError from deep inside the loader.
        """
        if not path.exists():
            logger.warning("BM25 index file not found: %s", path)
            return

        if path.stat().st_size > self.MAX_INDEX_SIZE_BYTES:
            raise ValueError(
                f"BM25 index exceeds maximum allowed size of "
                f"{self.MAX_INDEX_SIZE_BYTES} bytes: {path}"
            )

        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Corrupt BM25 index file (invalid JSON): {path}") from exc

        # Schema mismatches are corrupt *file content* (ValueError), not
        # programmer type errors — hence no switch to TypeError here.
        if not isinstance(raw, dict):
            raise ValueError("Corrupt BM25 index file: top level must be a JSON object")  # noqa: TRY004
        doc_ids = raw.get("doc_ids")
        doc_map_raw = raw.get("doc_map")
        if not isinstance(doc_ids, list) or not all(isinstance(d, str) for d in doc_ids):
            raise ValueError("Corrupt BM25 index file: 'doc_ids' must be a list of strings")
        if not isinstance(doc_map_raw, dict):
            raise ValueError("Corrupt BM25 index file: 'doc_map' must be a JSON object")  # noqa: TRY004
        if len(doc_ids) != len(set(doc_ids)) or set(doc_ids) != set(doc_map_raw):
            raise ValueError("Corrupt BM25 index file: doc_ids/doc_map mismatch")
        for key, value in doc_map_raw.items():
            if (
                not isinstance(key, str)
                or not isinstance(value, list)
                or len(value) != 2
                or not isinstance(value[0], str)
                or not isinstance(value[1], dict)
            ):
                raise ValueError(f"Corrupt BM25 index file: malformed entry for {key!r}")

        self._doc_ids = doc_ids
        self._doc_map = {k: (v[0], v[1]) for k, v in doc_map_raw.items()}

        if not self._doc_ids:
            # BM25Okapi([]) divides by corpus size (ZeroDivisionError);
            # an empty-but-valid file is simply an empty index.
            self._bm25 = None
            logger.info("BM25 index loaded: empty index")
            return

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
