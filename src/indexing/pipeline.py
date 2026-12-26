"""
Indexing Pipeline Orchestrator.

Wires together the complete indexing workflow:
Load RFCs -> Chunk -> Embed -> Upsert to ChromaDB -> Build BM25 -> Persist
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from src.config import PipelineConfig
from src.indexing.bm25_index import BM25Index
from src.indexing.embedder import SentenceTransformerEmbedder
from src.indexing.vector_store import ChromaVectorStore
from src.ingestion.chunker import Chunk, RFCStructuralChunker
from src.ingestion.loader import RFCLoader

logger = logging.getLogger(__name__)


class IndexingPipeline:
    """
    End-to-end indexing pipeline for RFC documents.

    USAGE:
        config = PipelineConfig()
        pipeline = IndexingPipeline(config)
        pipeline.run(source_dir=Path("data/source"))

    Supports incremental indexing: if source files have not changed since
    the last run (detected via SHA-256 content hashes), the pipeline skips
    re-embedding and returns immediately.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

        self.loader = RFCLoader(
            strip_boilerplate=self.config.ingestion.strip_boilerplate,
            supported_extensions=self.config.ingestion.supported_extensions,
        )
        self.chunker = RFCStructuralChunker(
            max_chunk_tokens=self.config.ingestion.max_chunk_tokens,
            chunk_overlap_tokens=self.config.ingestion.chunk_overlap_tokens,
            strip_boilerplate=self.config.ingestion.strip_boilerplate,
            strip_references=self.config.ingestion.strip_references,
            preserve_code_blocks=self.config.ingestion.preserve_code_blocks,
            code_ceiling_multiplier=self.config.ingestion.code_ceiling_multiplier,
            code_min_indent=self.config.ingestion.code_min_indent,
        )
        self.embedder = SentenceTransformerEmbedder(
            model_name=self.config.indexing.embedding_model,
            batch_size=32,
            normalize=True,
        )
        self.vector_store = ChromaVectorStore(
            persist_directory=self.config.indexing.vector_store_path,
            collection_name=self.config.indexing.collection_name,
        )
        self.bm25_index = BM25Index()

    @property
    def bm25_path(self) -> Path:
        """BM25 index lives beside (not inside) the Chroma store."""
        return self.config.indexing.vector_store_path.parent / "bm25_index.json"

    @property
    def manifest_path(self) -> Path:
        """Index manifest lives beside the Chroma store and BM25 index."""
        return self.config.indexing.vector_store_path.parent / "index_manifest.json"

    # ------------------------------------------------------------------
    # Incremental indexing helpers
    # ------------------------------------------------------------------

    # Reserved manifest key holding the indexing-config fingerprint (see
    # _config_fingerprint). Manifests written before this key existed
    # simply never match and trigger one full re-index — the safe outcome.
    _FINGERPRINT_KEY = "__config_fingerprint__"

    def _config_fingerprint(self) -> str:
        """Hash every config value that changes the *content* of the index.

        The file-hash manifest alone cannot detect configuration changes:
        swapping the embedding model or chunking parameters with unchanged
        sources would otherwise be treated as "unchanged" and keep serving
        stale chunks/embeddings built under the old configuration.
        """
        payload = {
            "ingestion": {
                "supported_extensions": list(self.config.ingestion.supported_extensions),
                "max_chunk_tokens": self.config.ingestion.max_chunk_tokens,
                "chunk_overlap_tokens": self.config.ingestion.chunk_overlap_tokens,
                "strip_boilerplate": self.config.ingestion.strip_boilerplate,
                "strip_references": self.config.ingestion.strip_references,
                "preserve_code_blocks": self.config.ingestion.preserve_code_blocks,
                # Both parameters change chunk boundaries (code-block
                # preservation ceiling and code-indent threshold); omitting
                # them made the incremental skip serve a stale index built
                # under different chunking after a config-only change.
                "code_ceiling_multiplier": self.config.ingestion.code_ceiling_multiplier,
                "code_min_indent": self.config.ingestion.code_min_indent,
            },
            "indexing": {
                "embedding_model": self.config.indexing.embedding_model,
                "embedding_dimensions": self.config.indexing.embedding_dimensions,
                "collection_name": self.config.indexing.collection_name,
            },
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _compute_manifest(self, source_dir: Path) -> dict[str, str]:
        """Compute SHA-256 hash for each supported file in source_dir."""
        manifest: dict[str, str] = {}
        if not source_dir.exists():
            return manifest
        candidates = sorted(
            {
                p
                for ext in self.config.ingestion.supported_extensions
                for p in source_dir.glob(f"*{ext}")
            }
        )
        for path in candidates:
            try:
                size = path.stat().st_size
                # Same ceiling the loader enforces; hashing happens before
                # loading, so the unbounded read must be guarded here too.
                if size > RFCLoader.MAX_FILE_SIZE_BYTES:
                    logger.warning("Skipping oversized file in manifest: %s", path.name)
                    continue
                content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError as exc:
                # Vanished/unreadable between glob and read: skip it here;
                # the loader surfaces the definitive error in Phase 1.
                logger.warning("Skipping unreadable file in manifest: %s (%s)", path.name, exc)
                continue
            manifest[path.name] = content_hash
        return manifest

    def _load_manifest(self) -> dict[str, str]:
        """Load previously saved manifest from disk.

        A corrupt/tampered manifest is treated as "no manifest" (full
        re-index) rather than crashing the pipeline or, worse, being
        trusted for the incremental-skip decision.
        """
        if not self.manifest_path.exists():
            return {}
        try:
            if self.manifest_path.stat().st_size > 1024 * 1024:
                raise ValueError("manifest exceeds maximum allowed size")
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            logger.warning("Ignoring unreadable/corrupt index manifest: %s", exc)
            return {}
        if not isinstance(raw, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw.items()
        ):
            logger.warning("Ignoring index manifest with unexpected schema")
            return {}
        return raw

    def _save_manifest(self, manifest: dict[str, str]) -> None:
        """Persist manifest to disk."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _load_existing_index(self) -> bool:
        """Load the saved BM25 index and check that both stores still match.

        A corrupt/unreadable BM25 file returns False (full re-index)
        rather than propagating: this path runs inside the incremental
        "unchanged?" check, and crashing there would make a corrupt index
        unrecoverable without manual file deletion. (The manifest path
        already degrades the same way.)
        """
        if not self.bm25_path.exists():
            return False
        try:
            self.bm25_index.load(self.bm25_path)
        except (ValueError, OSError) as exc:
            logger.warning("Existing BM25 index unreadable; forcing re-index: %s", exc)
            return False
        count = self.bm25_index.count()
        return count > 0 and count == self.vector_store.count()

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(self, source_dir: Path) -> dict[str, int | str]:
        """
        Execute the full indexing pipeline.

        Args:
            source_dir: Directory containing RFC .txt files.

        Returns:
            Dictionary with indexing statistics and status.

        Raises:
            ValueError: If no documents/chunks found, or embedding count mismatch.
        """
        logger.info("Starting indexing pipeline for %s", source_dir)

        # Phase 0: Incremental check via content hashes + config fingerprint
        current_manifest = self._compute_manifest(source_dir)
        previous_manifest = self._load_manifest()
        previous_fingerprint = previous_manifest.pop(self._FINGERPRINT_KEY, None)
        current_fingerprint = self._config_fingerprint()

        if (
            current_manifest
            and current_manifest == previous_manifest
            and previous_fingerprint == current_fingerprint
            and self._load_existing_index()
        ):
            logger.info("No source file changes detected; skipping re-index")
            return {
                "status": "unchanged",
                "documents": len(current_manifest),
                "chunks": 0,
                "vector_store_count": self.vector_store.count(),
                "bm25_count": self.bm25_index.count(),
            }

        # Phase 1: Load documents
        documents = self.loader.load_directory(source_dir)
        if not documents:
            raise ValueError(f"No documents found in {source_dir}")
        logger.info("Loaded %d documents", len(documents))

        # Phase 2: Chunk all documents
        all_chunks: list[Chunk] = []
        for doc in documents:
            chunks = self.chunker.chunk(doc)
            all_chunks.extend(chunks)
            logger.info(
                "RFC %d: %d chunks generated",
                doc.rfc_number,
                len(chunks),
            )

        if not all_chunks:
            raise ValueError("Chunking produced zero chunks")
        logger.info("Total chunks: %d", len(all_chunks))

        # Phase 3: Generate embeddings
        logger.info("Generating embeddings for %d chunks", len(all_chunks))
        chunk_texts = [c.content for c in all_chunks]
        embeddings = self.embedder.embed_batch(chunk_texts)

        if len(embeddings) != len(all_chunks):
            raise ValueError(
                f"Embedding count ({len(embeddings)}) != chunk count ({len(all_chunks)})"
            )

        if embeddings and len(embeddings[0]) != self.config.indexing.embedding_dimensions:
            raise ValueError(
                f"Embedding dimension ({len(embeddings[0])}) does not match configured "
                f"embedding_dimensions ({self.config.indexing.embedding_dimensions}) "
                f"for model {self.config.indexing.embedding_model!r}; "
                "update IndexingConfig.embedding_dimensions when changing models"
            )

        # Phase 4: Upsert to ChromaDB
        logger.info("Upserting to ChromaDB...")
        self.vector_store.clear()  # drop chunks left over from older sources
        self.vector_store.upsert_chunks(all_chunks, embeddings)

        # Phase 5: Build BM25 index
        logger.info("Building BM25 index...")
        self.bm25_index.build_index(all_chunks)

        # Phase 6: Persist BM25 index to disk
        self.bm25_index.save(self.bm25_path)

        # Phase 7: Save manifest for next incremental check
        self._save_manifest({**current_manifest, self._FINGERPRINT_KEY: current_fingerprint})

        stats: dict[str, int | str] = {
            "status": "indexed",
            "documents": len(documents),
            "chunks": len(all_chunks),
            "vector_store_count": self.vector_store.count(),
            "bm25_count": self.bm25_index.count(),
        }

        logger.info("Indexing complete: %s", stats)
        return stats

    def clear(self) -> None:
        """Clear all indices (for fresh re-indexing)."""
        logger.warning("Clearing all indices...")
        self.vector_store.clear()
        self.bm25_index.clear()
        if self.bm25_path.exists():
            self.bm25_path.unlink()
        if self.manifest_path.exists():
            self.manifest_path.unlink()
        logger.info("All indices cleared")

    def get_stats(self) -> dict[str, int]:
        """Get current index statistics without re-indexing."""
        return {
            "vector_store_count": self.vector_store.count(),
            "bm25_count": self.bm25_index.count(),
        }
