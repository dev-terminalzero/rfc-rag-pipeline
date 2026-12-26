# RFC RAG Pipeline: hybrid search over IETF standards

[![CI Pipeline](https://github.com/dev-terminalzero/rfc-rag-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/dev-terminalzero/rfc-rag-pipeline/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An AI infrastructure system that implements Retrieval-Augmented Generation (RAG) over technical IETF RFC documentation using BM25 Okapi lexical ranking, ChromaDB vector embedding storage, structural chunking, and hybrid search fusion.

---

## Core Components

- `RFCStructuralChunker`: 5-phase structural fragmentation (parse, classify, filter, merge, split) for technical RFC documents (`src/ingestion/chunker.py`)
- `BM25Index`: Lexical frequency-based document ranking for exact term matching (`src/indexing/bm25_index.py`)
- `ChromaVectorStore`: Dense semantic vector embedding storage and retrieval (`src/indexing/vector_store.py`)
- `HybridSearchEngine`: Orchestrates dense + BM25 retrieval, `ReciprocalRankFusion`, and optional cross-encoder reranking (`src/retrieval/hybrid_search.py`)

## Security

Highlights (full policy in [SECURITY.md](SECURITY.md)):

- **Embedded-only vector store**: ChromaDB runs in-process via `PersistentClient`; this project never exposes it as an HTTP server.
- **Dependency hygiene**: upstream `orjson` is excluded in favor of the patched `meteorjson` fork (see Quickstart), with weekly `pip-audit`, Bandit, and secret scanning in CI.
- **Input and generation defenses**: validation, prompt-injection detection, and sandboxed generation (`src/security/`, `src/generation/`).

See [SECURITY.md](SECURITY.md), the [dependency playbook](docs/dependency-playbook.md), and [docs/security-audit-2026-12-26.md](docs/security-audit-2026-12-26.md).

---

## Quickstart

```bash
pip install -e ".[dev]"
pip uninstall orjson   # dormant upstream copy pip leaves behind; this project uses the patched meteorjson fork (see SECURITY.md)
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

Example output (first BM25 hit for this query; hybrid search returns the same metadata and content shape):

```text
{'rfc_number': 8446, 'section_number': '2.2', 'block_type': 'prose'} Section 2.2. Resumption and Pre-Shared Key (PSK)

Although TLS PSKs can be estab
```

LLM generation additionally requires `OPENAI_API_KEY` in the environment: see `.env.example` for the expected variables (export it in your shell or secret manager; never commit a real `.env`).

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

## Evaluation

The repository ships a small golden set (`data/evaluation_set.json`, 5 samples) covering both bundled RFCs. The harness scores dense-only, BM25-only, hybrid RRF, and hybrid-plus-reranker retrieval on Recall@5, MRR, and keyword coverage:

```bash
python -m evaluation.run_eval        # needs an existing index first (see Quickstart); downloads models on first run
python -m evaluation.run_indent_ab   # A/B the chunker code_min_indent threshold (default 3,4), isolated index per threshold
```

Treat the 5-sample results as a sanity check, not a benchmark. The threshold sweep and the maintainer-run A/B behind the current `code_min_indent = 4` default are documented in [docs/qa-check-2026-12-26.md](docs/qa-check-2026-12-26.md) (follow-up 5).

---

## Future Work

The pipeline is complete for its current scope (indexing and hybrid search over the bundled RFC 8446 and RFC 9110 texts in `data/source/`). The following are optional directions for new work, not outstanding fixes. No dates are committed to them:

- **User interface**: a small web UI or CLI demo over `HybridSearchEngine` so users can search and inspect retrieved sections (with metadata/provenance) without writing Python.
- **Larger corpus**: expand beyond the two bundled RFCs: harvest more plain-text RFCs into `data/source/`, and consider additional input formats (only `.txt` is supported today).
- **Search features**: e.g. metadata filters (RFC number, section), query rewriting/expansion, and tuning of fusion/reranking weights, validated with the evaluation harness (`evaluation/run_eval.py`, `evaluation/run_indent_ab.py`) before adopting defaults. (The chunker's `code_min_indent` threshold is already configurable for exactly this kind of A/B experiment; see `docs/qa-check-2026-12-26.md` and the Evaluation section above.)

Date-bound maintenance items (the `meteorjson` successor decision before 2027-05-31 and watching the weekly `pip-audit` for a patched ChromaDB) are tracked in [SECURITY.md](SECURITY.md), which is the single source of truth for them; execution steps live in the [dependency playbook](docs/dependency-playbook.md).

---

## License

Released under the [MIT License](LICENSE).

## Documentation

- [SECURITY.md](SECURITY.md): security policy, supported versions, and dependency invariants.
- [Dependency playbook](docs/dependency-playbook.md): step-by-step procedures for the trigger-bound upgrades (`meteorjson` successor decision, ChromaDB pin bump).
- [Security audit](docs/security-audit-2026-12-26.md): 2026-12-26 findings register, fixes, residual risks, and re-run instructions.
- [QA check](docs/qa-check-2026-12-26.md): quality-audit report and follow-ups, including the code-indent experiment.
- [WBS](docs/WBS.md): PMBOK/IEEE work breakdown structure.

Maintainer: Earl John Plaza (solo project)
