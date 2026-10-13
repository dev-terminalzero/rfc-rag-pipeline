# RFC-RAG Pipeline

[![CI Quality Gate](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/ci.yml)
[![Security Audit](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/security.yml/badge.svg)](https://github.com/earljohn-spec/rfc-rag-pipeline/actions/workflows/security.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Code Style: Ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Type Checked: Mypy](https://img.shields.io/badge/type%20checked-mypy-blue.svg)](https://mypy-lang.org/)

An evaluation-driven Retrieval-Augmented Generation (RAG) system engineered specifically for querying technical standards and protocol specifications (RFC 8446 TLS 1.3 and RFC 9110 HTTP Semantics).

Built from scratch in Python without high-level framework wrappers (no LangChain, no LlamaIndex) to maintain full control over data flow, rank fusion mathematics, and runtime security boundaries.

---

## The Problem

Standard vector-only RAG pipelines fail when applied to technical protocol specifications for three structural reasons:

1. **Naive Chunking Destroys Context**: Fixed-character and arbitrary token splitters cut across ABNF grammars, protocol message formats, and sub-section boundaries, divorcing technical paragraphs from their parent section headings.
2. **Dense Embeddings Miss Exact Identifiers**: Semantic bi-encoders struggle with exact keyword lookups for protocol constants, error codes, and message types (such as `ClientHello`, `0-RTT`, `ECDHE`, or `429 Too Many Requests`).
3. **Absence of Adversarial Defenses**: Off-the-shelf RAG implementations lack guardrails against prompt extraction, indirect prompt injection within reference text, path traversal, and SSRF.

---

## System Architecture

```text
                    +---------------------------------------------+
                    |           INGESTION AND CHUNKING             |
                    +---------------------------------------------+
  Raw RFC (.txt) --> [5-Phase Structural Chunker] --+--> ChromaDB (Dense Vector Store)
                     - Hierarchical Section Parser  |
                     - Block Classifier (Code/Prose)+--> BM25 Index (Sparse Inverted Index)
                     - Bottom-Up Hierarchical Merge

                    +---------------------------------------------+
                    |           HYBRID RETRIEVAL AND FUSION        |
                    +---------------------------------------------+
  User Query ------> [Input Allowlist Validator]
                           |
                           +--> Dense Search (Top-20) --+
                           |                            +--> [Reciprocal Rank Fusion (k=60)]
                           +--> BM25 Search  (Top-20) --+                  |
                                                                           v
                                                              [Cross-Encoder Reranker]
                                                              (ms-marco-MiniLM-L-6-v2)
                                                                           | Top-5
                                                                           v
                    +---------------------------------------------+
                    |        SANDBOXED GENERATION AND SECURITY     |
                    +---------------------------------------------+
                                                              [LLM Sandwich Guardrail]
                                                              - Dynamic Canary Tokens
                                                              - Citation Extraction
                                                                           |
                                                                           v
                                                                   Grounded Response