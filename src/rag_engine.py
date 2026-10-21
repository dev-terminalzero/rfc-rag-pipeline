import os
import re
import math
from typing import List, Dict, Any

class TextChunker:
    """Sliding-window text chunker for technical RFC standards."""
    def __init__(self, chunk_size: int = 50, overlap: int = 10):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += (self.chunk_size - self.overlap)
            if i >= len(words) - self.overlap and i < len(words):
                break
        return chunks

class MockVectorStore:
    """Vector storage and similarity search engine for RFC document chunks."""
    def __init__(self):
        self.documents: List[Dict[str, Any]] = []

    def add_documents(self, docs: List[Dict[str, Any]]):
        self.documents.extend(docs)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if not self.documents or not query:
            return []
        query_words = set(re.findall(r'\w+', query.lower()))
        scored_docs = []
        for doc in self.documents:
            doc_words = set(re.findall(r'\w+', doc.get("text", "").lower()))
            if not doc_words:
                similarity = 0.0
            else:
                overlap = len(query_words.intersection(doc_words))
                similarity = round(overlap / (len(query_words) + 1), 4)
            scored_docs.append({**doc, "score": similarity})
        scored_docs.sort(key=lambda x: x["score"], reverse=True)
        return scored_docs[:top_k]

class RAGPipeline:
    """End-to-end RAG workflow coordinator."""
    def __init__(self, chunker: TextChunker = None, store: MockVectorStore = None):
        self.chunker = chunker or TextChunker()
        self.store = store or MockVectorStore()

    def ingest_document(self, doc_id: str, content: str, metadata: Dict[str, Any] = None) -> int:
        chunks = self.chunker.chunk_text(content)
        docs = [
            {"id": f"{doc_id}_chunk_{idx}", "text": chunk, "metadata": metadata or {}}
            for idx, chunk in enumerate(chunks)
        ]
        self.store.add_documents(docs)
        return len(chunks)

    def query(self, prompt: str, top_k: int = 2) -> Dict[str, Any]:
        results = self.store.search(prompt, top_k=top_k)
        context = "\n---\n".join([r["text"] for r in results])
        return {
            "query": prompt,
            "context": context,
            "retrieved_chunks": len(results),
            "sources": results
        }