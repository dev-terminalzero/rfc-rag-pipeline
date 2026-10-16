# RFC-RAG Pipeline

Evaluation-driven Retrieval-Augmented Generation engine for technical RFCs.

Hybrid search (dense embeddings + BM25 keyword) with Reciprocal Rank Fusion,
cross-encoder reranking, and LLM-powered answer generation with security guardrails.

## Architecture

```text
                       +------------------+
                       |   RFC .txt Files |
                       +--------+---------+
                                |
                       +--------v---------+
                       |   RFC Loader     |
                       +--------+---------+
                                |
                       +--------v---------+
                       |  Structural      |
                       |  Chunker         |
                       +--------+---------+
                                |
                   +------------+------------+
                   |                         |
          +--------v---------+    +----------v-------+
          | Sentence-Trans.  |    | BM25Okapi        |
          | Embedder         |    | (JSON persisted) |
          +--------+---------+    +----------+-------+
                   |                         |
          +--------v---------+    +----------v-------+
          | ChromaDB         |    | Inverted Index   |
          | Vector Store     |    | (in-memory)      |
          +--------+---------+    +----------+-------+
                   |                         |
                   +------------+------------+
                                |
                       +--------v---------+
                       | Reciprocal Rank  |
                       | Fusion (k=60)    |
                       +--------+---------+
                                |
                       +--------v---------+
                       | Cross-Encoder    |
                       | Reranker         |
                       +--------+---------+
                                |
                       +--------v---------+
                       | LLM Generator    |
                       | (Optional)       |
                       +------------------+## Key Design Decisions

| Decision | Rationale |
|---|---|
| Hybrid retrieval (dense + sparse) | Embeddings capture semantics; BM25 captures exact terms (acronyms, protocol names) |
| Reciprocal Rank Fusion | Parameter-free score normalization across heterogeneous rankers (Cormack et al. 2009) |
| Structural chunking | RFCs have hierarchical sections; naive fixed-size splitting destroys cross-references |
| JSON persistence for BM25 | Eliminates deserialization RCE risk from pickle; BM25Okapi rebuilt deterministically on load |
| Immutable configuration | Frozen dataclasses prevent runtime mutation of pipeline parameters |
| No LangChain in default deps | Direct integration with ChromaDB, sentence-transformers, OpenAI SDK reduces attack surface |
| Security guardrails at every layer | Input validation, prompt injection detection, output sanitization, canary leak prevention |

## Project Structure

```text
rfc-rag-pipeline/
  src/
    config.py                  # Immutable pipeline configuration
    ingestion/
      loader.py                # RFC text file loader with metadata extraction
      chunker.py               # Section-aware structural chunker
    indexing/
      pipeline.py              # End-to-end indexing orchestrator
      embedder.py              # Sentence-transformer embedding wrapper
      vector_store.py          # ChromaDB persistent vector store
      bm25_index.py            # BM25Okapi sparse index (JSON persistence)
    retrieval/
      hybrid_search.py         # Dense + sparse search orchestration
      fusion.py                # Reciprocal Rank Fusion implementation
      reranker.py              # Cross-encoder reranking
    generation/
      llm.py                   # OpenAI answer generation
    security/
      input_validation.py      # Query sanitization and path traversal prevention
      llm_guardrails.py        # Prompt injection and canary leak detection
      pipeline_guard.py        # End-to-end security gate
  tests/                       # 56 tests covering all layers
  data/source/                 # RFC .txt files (RFC 8446, RFC 9110)
  pyproject.toml               # Project metadata and tool configuration
  run.ps1                      # PowerShell task runner (format, check, test)
## Quick Start

### Prerequisites

- Python >= 3.11
- Windows PowerShell 5.1+ (or pwsh 7+)

### Installation

    git clone https://github.com/earljohn-spec/rfc-rag-pipeline.git
    cd rfc-rag-pipeline
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

### Index RFCs

Place RFC .txt files in data/source/ (e.g., rfc8446.txt, rfc9110.txt), then:

    python -c "from pathlib import Path; from src.indexing.pipeline import IndexingPipeline; IndexingPipeline().run(Path('data/source'))"

### Run Quality Checks

    .\run.ps1 check

### Optional: Evaluation Dependencies

    pip install -e ".[eval]"

## Configuration

All configuration is defined in src/config.py as frozen dataclasses. Key parameters:

| Parameter | Default | Description |
|---|---|---|
| embedding_model | all-MiniLM-L6-v2 | Dense embedding model |
| collection_name | rfc_chunks | ChromaDB collection name |
| dense_top_k | 20 | Candidates from vector search |
| sparse_top_k | 20 | Candidates from BM25 search |
| rerank_top_k | 5 | Final results after reranking |
| rrf_smoothing_k | 60 | RRF smoothing constant |
| max_chunk_tokens | 512 | Maximum tokens per chunk |
| chunk_overlap_tokens | 50 | Overlap between adjacent chunks |

## Security Model

Defense-in-depth across four layers:

1. **Input Validation** -- Query length limits, character allowlisting, path traversal prevention
2. **Prompt Injection Detection** -- Pattern-based detection of jailbreak attempts and instruction overrides
3. **Output Sanitization** -- Blocks responses containing dangerous patterns (shell commands, SQL, file paths)
4. **Canary Leak Prevention** -- Detects and blocks exfiltration of system prompts or internal configuration

All checks are implemented in src/security/ and enforced by PipelineGuard before any LLM call.

## Tech Stack

| Component | Technology |
|---|---|
| Vector store | ChromaDB |
| Dense embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Sparse retrieval | rank-bm25 (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (custom) |
| LLM generation | OpenAI API |
| Evaluation | Ragas (optional) |
| Linting | Ruff |
| Type checking | mypy (strict) |
| Security scanning | Bandit, pip-audit |
| Testing | pytest, pytest-cov |

## License

MIT