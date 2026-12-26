"""Lightweight legacy RAG engine (testing/demo use).

.. warning::
    This module is a small self-contained teaching implementation. It is
    NOT the production pipeline: for untrusted input use
    ``PipelineSecurityGuard`` in front of ``HybridSearchEngine`` +
    ``LLMGenerator`` (allowlist validation, prompt-injection detection,
    sandboxed generation, output verification). This legacy pipeline
    applies input validation + injection detection and performs no LLM
    generation.
"""

from __future__ import annotations

import re
from typing import Any

from src.security.input_validation import InputValidator
from src.security.llm_guardrails import PromptInjectionDetector, ThreatLevel

MAX_CONTENT_LENGTH = 1_000_000
MAX_DOC_ID_LENGTH = 128


def _validate_top_k(top_k: int) -> int:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return top_k


class TextChunker:
    """Sliding-window text chunker for technical RFC standards."""

    def __init__(self, chunk_size: int = 50, overlap: int = 10) -> None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if (
            not isinstance(overlap, int)
            or isinstance(overlap, bool)
            or overlap < 0
            or overlap >= chunk_size
        ):
            # overlap >= chunk_size would make the sliding window advance
            # by zero/negative steps: an infinite loop (CPU DoS).
            raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> list[str]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) > MAX_CONTENT_LENGTH:
            raise ValueError(f"content exceeds maximum length of {MAX_CONTENT_LENGTH} characters")
        if not text or not text.strip():
            return []
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]
        chunks = []
        i = 0
        step = self.chunk_size - self.overlap  # >= 1, guaranteed above
        while i < len(words):
            chunk = " ".join(words[i : i + self.chunk_size])
            chunks.append(chunk)
            i += step
            if i >= len(words) - self.overlap and i < len(words):
                break
        return chunks


class MockVectorStore:
    """Vector storage and similarity search engine for RFC document chunks."""

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        if not isinstance(docs, list):
            raise TypeError("docs must be a list")
        self.documents.extend(docs)

    def search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        _validate_top_k(top_k)
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not self.documents or not query:
            return []
        query_words = set(re.findall(r"\w+", query.lower()))
        scored_docs = []
        for doc in self.documents:
            doc_words = set(re.findall(r"\w+", str(doc.get("text", "")).lower()))
            if not doc_words:
                similarity = 0.0
            else:
                overlap = len(query_words.intersection(doc_words))
                similarity = round(overlap / (len(query_words) + 1), 4)
            scored_docs.append({**doc, "score": similarity})
        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        return scored_docs[:top_k]


class RAGPipeline:
    """End-to-end RAG workflow coordinator (legacy/demo; see module warning)."""

    def __init__(
        self, chunker: TextChunker | None = None, store: MockVectorStore | None = None
    ) -> None:
        self.chunker = chunker or TextChunker()
        self.store = store or MockVectorStore()

    def ingest_document(
        self, doc_id: str, content: str, metadata: dict[str, Any] | None = None
    ) -> int:
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if len(doc_id) > MAX_DOC_ID_LENGTH:
            raise ValueError(f"doc_id exceeds maximum length of {MAX_DOC_ID_LENGTH}")
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if len(content) > MAX_CONTENT_LENGTH:
            raise ValueError(f"content exceeds maximum length of {MAX_CONTENT_LENGTH} characters")
        chunks = self.chunker.chunk_text(content)
        docs = [
            {"id": f"{doc_id}_chunk_{idx}", "text": chunk, "metadata": metadata or {}}
            for idx, chunk in enumerate(chunks)
        ]
        self.store.add_documents(docs)
        return len(chunks)

    def query(self, prompt: str, top_k: int = 2) -> dict[str, Any]:
        _validate_top_k(top_k)
        # Fail closed: only allowlist-validated, injection-free queries
        # reach retrieval. (The production path wraps this same policy
        # in PipelineSecurityGuard; see module warning.)
        validated = InputValidator.validate_query(prompt)
        analysis = PromptInjectionDetector().analyze(validated.sanitized)
        if analysis.threat_level != ThreatLevel.SAFE:
            raise ValueError("Query rejected: potential prompt injection detected")
        results = self.store.search(validated.sanitized, top_k=top_k)
        context = "\n---\n".join([r["text"] for r in results])
        return {
            "query": prompt,
            "context": context,
            "retrieved_chunks": len(results),
            "sources": results,
        }
