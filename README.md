# Technical IETF Standard Retrieval-Augmented Generation Pipeline (`rfc-rag-pipeline`)

[![CI Pipeline](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/ci.yml)
[![Tests Passing](https://img.shields.io/badge/Pytest-79%20Passing-emerald?style=flat-square)](https://github.com/earljohn-spec/rfc-rag-pipeline)
[![Governance](https://img.shields.io/badge/Governance-PMBOK%20%2F%20IEEE%20WBS-blue?style=flat-square)](docs/WBS.md)
[![Institution](https://img.shields.io/badge/Institution-DNSC%20Panabo-amber?style=flat-square)](https://github.com/earljohn-spec)

AI Infrastructure system implementing Retrieval-Augmented Generation (RAG) over technical IETF RFC documentation using BM25 Okapi lexical ranking, ChromaDB vector embedding storage, sliding-window chunking, and hybrid search fusion.

---

## Core Components
- `SlidingWindowChunker` — Context-preserving text fragmentation for technical RFC documents
- `BM25OkapiIndexer` — Lexical frequency-based document ranking for exact term matching
- `ChromaVectorStore` — Dense semantic vector embedding storage and retrieval
- `HybridRankFusion` — Reciprocal rank fusion (RRF) combining lexical and vector scores

---

## Quickstart & Testing

```bash
pip install rank-bm25 pytest fastapi httpx uvicorn pydantic numpy
python -m pytest tests/ -q

---

## Governance & Institution
- WBS Governance: Formally documented under PMBOK/IEEE standards in docs/WBS.md.
- Institution: Davao Del Norte State College of Panabo (BSIT 3rd Year)
- Role Authority: IT Project Manager (earljohn-spec)