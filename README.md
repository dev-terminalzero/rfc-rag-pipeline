# rfc-rag-pipeline

RAG pipeline for IETF RFCs. Hybrid retrieval (dense + BM25), structural chunking, RRF fusion.

## Problem

Generic RAG pipelines perform poorly on RFC documents for three specific reasons:

1. Fixed-size chunking destroys structure. RFCs are hierarchically organized
   (sections, subsections, appendices). Splitting at arbitrary token boundaries
   severs cross-references ("see Section 4.2.1") and separates normative
   statements from their context.

2. Dense-only retrieval misses exact terms. Protocol identifiers (TLS 1.3,
   HTTP/2, ECDHE), ABNF productions, and status codes require exact match.
   Embedding models conflate semantically similar but operationally distinct
   terms.

3. No evaluation feedback loop. Without systematic retrieval evaluation, you
   cannot distinguish between a pipeline that works and one that returns
   plausible-looking but incorrect context.

This pipeline addresses all three. It is not a general-purpose RAG framework.
It is purpose-built for the structure and vocabulary of IETF RFCs.

## Architecture

The pipeline is a DAG with two retrieval paths that converge at fusion:

    RFC .txt --> Loader --> Structural Chunker --> Embedder --> ChromaDB
                                                --> BM25Okapi --> JSON index

    Query --> Embedder --> ChromaDB (dense top-k)  --+
          --> BM25       --> BM25Okapi (sparse top-k) +--> RRF --> Reranker --> LLM

Ingestion. The loader strips RFC boilerplate (headers, copyright, TOC) and
extracts metadata. The chunker walks the section hierarchy, keeping each
section as a single chunk when possible and splitting only when a section
exceeds the token budget. Code blocks (ABNF, examples, ASCII diagrams) are
preserved atomically.

Retrieval. Two independent rankers produce candidate lists. Dense retrieval
(sentence-transformers, cosine similarity in ChromaDB) captures semantic
similarity. Sparse retrieval (BM25Okapi) captures exact term matches.
Reciprocal Rank Fusion (Cormack, Clarke & Buttcher 2009; k=60) merges the
two ranked lists without requiring score normalization across heterogeneous
rankers.

Generation. Top-k fused results are passed to an LLM (OpenAI) with a system
prompt that constrains output to retrieved context. Input queries are
validated and outputs are sanitized before reaching the caller.

## Trade-offs and Limitations

These are deliberate, not oversights:

- Incremental indexing via content hashes. The pipeline skips re-embedding
  when source files are unchanged. Full re-index triggers on any add, modify,
  or delete.

- No learned fusion. RRF is parameter-free but suboptimal compared to a
  trained fusion model. Chosen because training data for RFC-specific
  retrieval does not exist.

- BM25 rebuilds on load. The JSON index stores raw content, not the inverted
  index. BM25Okapi is reconstructed at load time. This avoids pickle
  deserialization (RCE risk) at the cost of a few seconds on startup.

- No API or transport layer. This is a library, not a service. No HTTP
  server, no WebSocket, no gRPC.

- Single-machine. ChromaDB in local persistent mode. No distributed store.

- Reranker is an interface. The cross-encoder slot exists but ships with a
  pass-through implementation. Wire in a real model for production use.

## Quick Start

    git clone https://github.com/earljohn-spec/rfc-rag-pipeline.git
    cd rfc-rag-pipeline
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

Place RFC .txt files in data/source/, then:

    .\run.ps1 check

First run downloads the embedding model (~90MB). No GPU required.

## Layout

    src/
      config.py              Frozen dataclass configuration
      ingestion/             Loader + structural chunker
      indexing/              Embedder, ChromaDB, BM25, pipeline orchestrator
      retrieval/             Hybrid search, RRF, reranker
      generation/            OpenAI LLM wrapper
      security/              Input validation, injection detection, output guards
    tests/                   56 tests, all layers

All parameters have defaults in src/config.py. Override via constructor
arguments. See the PipelineConfig docstring for the full list.

## Development

    .\run.ps1 format    # ruff format
    .\run.ps1 check     # ruff + mypy + pytest

Evaluation deps are optional: pip install -e ".[eval]" (pulls in ragas,
which transitively depends on LangChain -- kept out of the default install
for this reason).
## Security

The pipeline implements defense-in-depth against the OWASP LLM Top 10 threat categories relevant to RAG systems.

**Input layer:**
- Reject-by-default allowlist validation (alphanumeric + standard punctuation, max 2,000 characters).
- Path traversal defense via `resolve()` + `relative_to()` boundary checking.
- SSRF protection with DNS resolution verification against private, loopback, link-local, and cloud metadata IP ranges (169.254.0.0/16, 100.100.100.0/24).
- Log injection prevention (newlines and control characters stripped before logging).

**Prompt layer:**
- 13-pattern heuristic prompt injection detector covering instruction override, role hijacking, system prompt extraction, and special token injection.
- Per-request canary token embedded in the system prompt. If the LLM echoes the canary, the response is blocked — this detects successful prompt extraction attacks.
- Sandwich message architecture: system instructions, then retrieved context explicitly labeled as untrusted reference material with instructions not to follow embedded commands, then the user query wrapped in XML tags.

**Output layer:**
- Post-generation scanning for executable patterns (script tags, javascript URIs, os.system, subprocess calls).
- Canary token leak check on every response.
- Generic error messages returned to the caller; real exceptions logged server-side only.

**Audit:**
- Structured AuditEvent logging with timestamp, user ID, threat level, action taken, and latency for every query.

**Known limitations:**
- Prompt injection detection is heuristic. Sophisticated encoded or few-shot jailbreaks may bypass regex patterns. The canary token and sandwich architecture provide additional layers but are not guarantees.
- Input allowlist is ASCII-only. Non-Latin scripts are rejected. Acceptable for RFC content but would need expansion for multilingual use.
- DNS-based SSRF checks are subject to TOCTOU races between validation and fetch.