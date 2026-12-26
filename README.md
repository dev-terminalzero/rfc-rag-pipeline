# Technical IETF Standard Retrieval-Augmented Generation Pipeline (`rfc-rag-pipeline`)

[![CI Pipeline](https://github.com/dev-terminalzero/rfc-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/dev-terminalzero/rfc-rag-pipeline/actions/workflows/ci.yml)
[![Governance](https://img.shields.io/badge/Governance-PMBOK%20%2F%20IEEE%20WBS-blue?style=flat-square)](docs/WBS.md)
[![Institution](https://img.shields.io/badge/Institution-DNSC%20Panabo-amber?style=flat-square)](https://github.com/earljohn-spec)

AI Infrastructure system implementing Retrieval-Augmented Generation (RAG) over technical IETF RFC documentation using BM25 Okapi lexical ranking, ChromaDB vector embedding storage, structural chunking, and hybrid search fusion.

---

## Core Components

- `RFCStructuralChunker` — 5-phase structural fragmentation for technical RFC documents (`src/ingestion/chunker.py`)
- `BM25Index` — Lexical frequency-based document ranking for exact term matching (`src/indexing/bm25_index.py`)
- `ChromaVectorStore` — Dense semantic vector embedding storage and retrieval (`src/indexing/vector_store.py`)
- `HybridSearchEngine` — Orchestrates dense + BM25 retrieval, `ReciprocalRankFusion`, and optional cross-encoder reranking (`src/retrieval/hybrid_search.py`)

Security controls (input validation, prompt-injection detection, sandboxed generation) live in `src/security/`; see [SECURITY.md](SECURITY.md) and [docs/security-audit-2026-12-26.md](docs/security-audit-2026-12-26.md).

---

## Quickstart

```bash
pip install -e ".[dev]"
pip uninstall orjson   # dormant upstream copy pip leaves behind; this project uses the patched meteorjson fork — see SECURITY.md
```

With [uv](https://docs.astral.sh/uv/) you can instead install the fully locked dependency tree (upstream `orjson` is excluded automatically):

```bash
uv sync --locked --extra dev
```

Index the bundled RFCs (first run downloads the embedding model, ~90 MB) and search:

```python
from pathlib import Path

from src.config import PipelineConfig
from src.indexing.pipeline import IndexingPipeline
from src.retrieval.hybrid_search import HybridSearchEngine

config = PipelineConfig()
pipeline = IndexingPipeline(config)
print(pipeline.run(Path("data/source")))  # {"status": "indexed", ...}

engine = HybridSearchEngine(
    pipeline.vector_store, pipeline.bm25_index, pipeline.embedder
)
for hit in engine.search("How does TLS 1.3 achieve forward secrecy?"):
    print(hit.document.metadata, hit.document.content[:80])
```

LLM generation additionally requires `OPENAI_API_KEY` in the environment — see `.env.example` for the expected variables (export it in your shell or secret manager; never commit a real `.env`).

## Testing & Quality Gates

```bash
python -m pytest tests/ -q                              # full suite (model tests download models in CI)
python -m pytest tests/ -q -m "not needs_model_download"  # local run without model downloads (4 tests deselected)
python -m ruff check src/ tests/ evaluation/
python -m ruff format --check src/ tests/ evaluation/
python -m mypy src/                                     # strict mode, see mypy.ini
```

Windows contributors can use `.\run.ps1 test|lint|format|typecheck|check` instead.

---

## Future Work

The pipeline is complete for its current scope (indexing and hybrid search over the bundled RFC 8446 and RFC 9110 texts in `data/source/`). The following are optional directions for new work, not outstanding fixes — no dates are committed to them:

- **User interface** — a small web UI or CLI demo over `HybridSearchEngine` so users can search and inspect retrieved sections (with metadata/provenance) without writing Python.
- **Larger corpus** — expand beyond the two bundled RFCs: harvest more plain-text RFCs into `data/source/`, and consider additional input formats (only `.txt` is supported today).
- **Search features** — e.g. metadata filters (RFC number, section), query rewriting/expansion, and tuning of fusion/reranking weights, validated with `evaluation/run_eval.py` before adopting defaults. (The chunker's `code_min_indent` threshold is already configurable for exactly this kind of A/B experiment — see `docs/qa-check-2026-12-26.md`.)

Date-bound maintenance items — the `meteorjson` successor decision before 2027-05-31 and watching the weekly `pip-audit` for a patched ChromaDB — are tracked in [SECURITY.md](SECURITY.md), which is the single source of truth for them.

---

## Governance & Institution

- WBS Governance: Formally documented under PMBOK/IEEE standards in docs/WBS.md.
- Institution: Davao Del Norte State College of Panabo (BSIT 3rd Year)
- Role Authority: IT Project Manager (earljohn-spec)
