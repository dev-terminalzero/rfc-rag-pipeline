"""

ChromaDB vector store wrapper for persistent embedding storage.



FEATURES:

- Persistent storage on disk

- Metadata filtering (RFC number, section, block type)

- Cosine similarity search

- Idempotent upserts via chunk_id

"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chromadb.api.client import ClientAPI  # type: ignore[attr-defined]
    from chromadb.api.models.Collection import Collection


from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """

    Wrapper around ChromaDB for RFC chunk storage and retrieval.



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

        self._client: ClientAPI | None = None

        self._collection: Collection | None = None

    @property
    def client(self) -> ClientAPI:
        """Lazy-initialize ChromaDB client."""

        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            logger.info("Initializing ChromaDB at %s", self.persist_directory)

            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(anonymized_telemetry=False),
            )

        return self._client

    @property
    def collection(self) -> Collection:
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

        metadatas: list[dict[str, object]] = [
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
            embeddings=embeddings,  # type: ignore[arg-type]
            documents=documents,
            metadatas=metadatas,  # type: ignore[arg-type]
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

        where: dict[str, object] = {}

        if rfc_number is not None:
            where["rfc_number"] = rfc_number

        if block_type is not None:
            where["block_type"] = block_type

        results = self.collection.query(
            query_embeddings=[query_embedding],  # type: ignore[arg-type]
            n_results=top_k,
            where=where if where else None,  # type: ignore[arg-type]
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids")

        if not ids or not ids[0]:
            return []

        docs = results.get("documents") or []

        metas = results.get("metadatas") or []

        dists = results.get("distances") or []

        out: list[tuple[str, str, dict[str, object], float]] = []

        for i, cid in enumerate(ids[0]):
            doc = docs[0][i] if docs and docs[0] else ""

            raw_meta = metas[0][i] if metas and metas[0] else {}

            meta: dict[str, object] = dict(raw_meta)

            dist = dists[0][i] if dists and dists[0] else 0.0

            out.append((cid, doc, meta, dist))

        return out

    def count(self) -> int:
        """Return total number of chunks in the collection."""

        return self.collection.count()

    def clear(self) -> None:
        """Delete all chunks from the collection."""

        logger.warning("Clearing all chunks from collection: %s", self.collection_name)

        self.client.delete_collection(self.collection_name)

        self._collection = None
