"""
ChromaDB vector store wrapper for persistent embedding storage.

FEATURES:
- Persistent storage on disk
- Metadata filtering (RFC number, section, block type)
- Cosine similarity search
- Idempotent upserts via chunk_id
- Graceful clear (handles missing collections)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

try:
    import meteorjson as _meteorjson

    # Pin `orjson` to the patched meteorjson fork BEFORE chromadb imports
    # it (chromadb does `import orjson` internally). The meteorjson[orjson]
    # extra normally installs a .pth startup finder that does the same
    # aliasing, but that finder is absent under `python -S` and embedded
    # interpreters, where upstream orjson (unfixed PYSEC-2026-4403..4406,
    # incl. serializer heap-buffer overflows) would otherwise load.
    # Force-assign (not setdefault) so even a previously imported upstream
    # module is displaced for chromadb's subsequent import.
    sys.modules["orjson"] = _meteorjson
except ImportError:  # pragma: no cover - meteorjson is a hard dependency
    pass

import chromadb
from chromadb.config import Settings

from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """
    Wrapper around ChromaDB for RFC chunk storage and retrieval.

    EMBEDDED-ONLY SECURITY INVARIANT: this wrapper uses
    ``chromadb.PersistentClient`` (local, in-process) exclusively. It must
    never be pointed at, or exposed as, a Chroma HTTP server - the
    server-side collection/RBAC advisories (PYSEC-2026-3813/3814/3815,
    CVE-2026-45829+) are not reachable from embedded use, but would be if
    a server were ever deployed from this dependency.

    SCHEMA:
    - id: chunk_id (string, unique)
    - embedding: vector (float array)
    - metadata: dict with rfc_number, section_number, block_type, etc.
    """

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "rfc_chunks",
    ) -> None:
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self._client: Any = None
        self._collection: Any = None

    @property
    def client(self) -> Any:
        """Lazy-initialize ChromaDB client."""
        if self._client is None:
            logger.info("Initializing ChromaDB at %s", self.persist_directory)
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )
        return self._client

    @property
    def collection(self) -> Any:
        """Lazy-initialize ChromaDB collection."""
        if self._collection is None:
            logger.info("Getting or creating collection: %s", self.collection_name)
            self._collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("Collection has %d documents", self._collection.count())
        return self._collection

    def upsert_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """
        Upsert chunks with their embeddings (idempotent by chunk_id).

        Args:
            chunks: List of Chunk objects with metadata.
            embeddings: List of embedding vectors (same length as chunks).
        """
        if not chunks:
            logger.warning("No chunks to upsert")
            return

        if len(chunks) != len(embeddings):
            raise ValueError(f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})")

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "rfc_number": c.rfc_number,
                "rfc_title": c.rfc_title,
                "section_number": c.section_number,
                "section_title": c.section_title,
                "block_type": c.block_type.value,
                "chunk_index": c.chunk_index,
                "token_count": c.token_count,
            }
            for c in chunks
        ]

        logger.info("Upserting %d chunks to ChromaDB", len(chunks))
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.info("Upsert complete. Collection size: %d", self.collection.count())

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        rfc_number: int | None = None,
        block_type: str | None = None,
    ) -> list[tuple[str, str, dict[str, object], float]]:
        """
        Cosine similarity search with optional metadata filtering.

        Args:
            query_embedding: Query vector.
            top_k: Number of results to return.
            rfc_number: Filter by RFC number (optional).
            block_type: Filter by block type (optional).

        Returns:
            List of (chunk_id, content, metadata, distance) tuples.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not query_embedding:
            raise ValueError("query_embedding must be a non-empty vector")

        where: dict[str, object] = {}
        if rfc_number is not None:
            where["rfc_number"] = rfc_number
        if block_type is not None:
            where["block_type"] = block_type

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where if where else None,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids")
        if not ids or not ids[0]:
            return []

        docs = results.get("documents") or [[]]
        metas = results.get("metadatas") or [[]]
        dists = results.get("distances") or [[]]

        out: list[tuple[str, str, dict[str, object], float]] = []
        for i, cid in enumerate(ids[0]):
            doc = docs[0][i] if i < len(docs[0]) else ""
            raw_meta = metas[0][i] if i < len(metas[0]) else {}
            meta: dict[str, object] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            dist = float(dists[0][i]) if i < len(dists[0]) else 0.0
            out.append((cid, doc, meta, dist))
        return out

    def count(self) -> int:
        """Return total number of chunks in the collection.

        Degrades to 0 on any ChromaDB failure (callers use this for
        empty-store checks), but logs a warning: previously the bare
        swallow made real store outages indistinguishable from an
        empty collection.
        """
        try:
            return int(self.collection.count())
        except Exception as exc:  # noqa: BLE001 - graceful degrade, but logged
            logger.warning(
                "ChromaDB count failed for collection %s; returning 0 (%s: %s)",
                self.collection_name,
                type(exc).__name__,
                str(exc).replace("\n", " ")[:200],
            )
            return 0

    def clear(self) -> None:
        """Delete all chunks from the collection (graceful if missing)."""
        logger.warning("Clearing all chunks from collection: %s", self.collection_name)
        try:
            self.client.delete_collection(self.collection_name)
        except Exception as exc:  # noqa: BLE001 - Collection may not exist yet
            logger.debug(
                "Collection %s did not exist, skipping delete: %s",
                self.collection_name,
                exc,
            )
        self._collection = None
