# Security Audit — 2026-12-26

**Scope:** `src/`, `evaluation/`, `tests/`, `pyproject.toml`, GitHub Actions
workflows, and git history (working tree + all commits) of
`dev-terminalzero/rfc-rag-pipeline` on branch
`arena/349a0953-rfc-rag-pipeline`.

**Methods**

| Method | Tool / technique |
|---|---|
| SAST | Bandit 1.9.4 (`bandit -r src/ -ll -ii`, plus all-severity pass) |
| SAST (2nd engine) | Ruff 0.17.8, `S` (flake8-bandit) rule set on `src/` + `evaluation/` |
| Dependency audit | pip-audit 2.10.1: project resolver + installed-tree (environment) audit, the CI gate; follow-up migration of `orjson` → `meteorjson` verified with CVE-shape payloads and a from-scratch venv |
| Secret scan | Known-token pattern search (AWS/GitHub/OpenAI/PEM/…) over working tree **and full git history**; credential-assignment review |
| Dangerous-pattern review | Manual grep for `eval/exec/subprocess/pickle/yaml.load/shell=True/trust_remote_code/verify=False`, weak hashing, network sinks |
| Dynamic probes | Executable proof-of-concept scripts for every suspected finding (guard bypass, log forging, symlink escape, corrupt-file handling, `top_k` slicing, chunker loop, ReDoS timing) |
| Tests | `pytest` full suite (see caveat below) |

---

## Verdict on "≥ 99% vulnerability-free"

**No honest audit can certify a literal percentage of "vulnerability-free",**
and this report does not. What can be stated precisely:

- **First-party code: 0 exploitable findings remain in the scanned scope.**
  Bandit (all severities) and Ruff `S` are clean on `src/`; every manually
  confirmed bypass found during this audit (register below) is fixed and
  covered by a regression test (`tests/test_security_hardening.py`, 27 tests).
- **Dependencies (installed tree, the CI audit method): every installed
  package is clean except ChromaDB's 3 server-only advisories, which are
  ignored with documented justification** (embedded `PersistentClient`
  only — never a Chroma server, so PYSEC-2026-3813/3814/3815 are
  unreachable; see Residual Risks). The one initially-flagged library
  that *was* in-process — upstream `orjson` — has been **eliminated**,
  not capped: see the follow-up below. (Note on metrics: pip-audit's
  *resolver* mode still lists `orjson` because it re-resolves ChromaDB's
  PyPI metadata; the installed-tree audit is the authoritative gate and
  is what CI runs.)
- **Secrets: none found** in tree or history.

If "vulnerability-free" is meant as *"no exploitable vulnerability in the
shipped configuration"*, the codebase meets it for everything scanned.
If it is meant as *"zero packages with any published advisory"*, the
3 ignored ChromaDB server advisories are the sole exception, blocked on
an upstream release (see Residual Risks).

> ⚠️ **Migration notes:** `pyproject.toml` now caps `chromadb<1.0.0` — an
> existing `chroma_data/` store created by ChromaDB 1.x must be deleted
> and re-indexed (`IndexingPipeline.clear()` then `run()`). Also run
> `pip uninstall orjson` after installing/refreshing a pip environment:
> pip cannot exclude ChromaDB's transitive orjson, unlike uv
> (`[tool.uv] exclude-dependencies` is configured). The dormant copy is
> never imported (see follow-up), but removing it keeps the tree clean.

---

## Follow-up (same day): orjson → meteorjson migration — closing the only actionable gap

The initial report capped `orjson<3.12.0`, which only removed
PYSEC-2026-4404. That was insufficient: 3.11.9 still carries
4403/4405/4406, and 4403/4405 affect *every* upstream version — **no
upstream orjson release is safe**, and ChromaDB exercises `orjson.dumps`/
`loads` in-process. A cap is not a fix for unpatched RCE-class bugs, so
the dependency was migrated outright:

- **Replacement:** `meteorjson[orjson]>=3.13.0,<4.0.0` — Trail of Bits'
  drop-in fork of orjson (3.13.0, 2026-12-09) with an orjson-3.13 API
  guarantee. Its changelog maps directly onto the advisories: output-buffer
  reservation/size-arithmetic fixes (4404/4406 class), allocation-failure
  handling, and *“preserve distinct object keys with colliding hashes”*
  (4403). Wheels ship an SBOM; wheel SHA-256 digests were verified against
  PyPI during this migration.
- **Import compatibility for ChromaDB:** ChromaDB's internal
  `import orjson` is served by the `[orjson]` extra (`meteorjson-orjson`
  0.1.0): a `.pth` startup finder (source inspected — ~40 lines, aliasing
  only) makes `import orjson` return the `meteorjson` module. Verified:
  `orjson is meteorjson` → `True`. Because that finder is absent under
  `python -S`/embedded interpreters (verified dynamically), `src/indexing/
  vector_store.py` additionally pins `sys.modules["orjson"] = meteorjson`
  before importing ChromaDB.
- **Exclusion of upstream orjson:** `[tool.uv] exclude-dependencies =
  ["orjson"]` for uv-resolved environments (the upstream-prescribed
  mechanism); CI additionally runs `pip uninstall -y orjson` (pip has no
  transitive-exclude) so the installed tree contains no orjson at all.
- **CVE-shape regression tests** (`TestMeteorjsonMigration`): nested-array
  and strings-then-numbers serializer payloads round-trip intact
  (4406/4404 shapes), a released `memoryview` is **rejected** instead of
  read-through (4405), distinct keys preserved (4403), import identity,
  and the `python -S` shim path via a child interpreter.
- **CI audit method corrected:** pip-audit 2.10.1's requirements-file mode
  re-resolves transitive dependencies from PyPI metadata even with
  `--no-deps` (verified: 88 packages audited for `chromadb==0.6.3`
  alone), which resurrects orjson via ChromaDB's metadata regardless of
  the installed tree. CI now runs a strict **environment (installed-tree)
  audit** after the uninstall step — it passes on the migrated tree
  (`No known vulnerabilities found, 3 ignored`) and demonstrably **fails**
  in an environment where vulnerable orjson 3.11.9 is installed.
- **Suite:** 103 tests pass in the migrated environment (full suite minus
  the 4 `sentence-transformers`/model-download tests), including with
  upstream orjson physically uninstalled.

---

## Findings fixed in this change

| # | Severity | Finding (all dynamically confirmed before fix) | Fix |
|---|---|---|---|
| F1 | Medium | `PipelineSecurityGuard` only blocked `MALICIOUS` (≥2 patterns). A single-pattern payload ("ignore previous instructions…", `<|im_start|>system…`) **executed unchecked**. Leetspeak/full-width/zero-width encodings evaded the detector entirely. | Guard now fails closed on any non-`SAFE` signal. Detector normalizes input (NFKC, zero-width removal, whitespace collapse, leetspeak folding) and gained patterns for token-extraction and "disregard everything above…" phrasing. |
| F2 | Medium | Legacy `src/rag_engine.py` bypassed all security layers, and `TextChunker(chunk_size=5, overlap=5)` looped forever (`i += 0`) — a CPU DoS. | Constructor validates `0 ≤ overlap < chunk_size`; content/doc-id size caps; `top_k` validation; queries now go through allowlist validation **and** injection detection. Module marked legacy/demo-only, production path pointed to `PipelineSecurityGuard` + `HybridSearchEngine`. |
| F3 | Low | Log forging: `user_id` was logged raw (embedded `\n` forged audit lines); validation errors returned unsanitized exception text; queries could contain raw newlines/control chars (`\s` in allowlist regex). | `user_id`/actions sanitized + truncated (`sanitize_for_log` extended to `\v \f ESC`); error returns sanitized; validator rejects C0 controls and collapses all whitespace runs to single spaces. |
| F4 | Low* | `validate_url`: CGNAT space `100.64.0.0/10` passes Python's `is_private` (SSRF to carrier-internal hosts); URLs with embedded credentials allowed; out-of-range port raised raw `ValueError`; hostname comparison not IDNA-hardened. \*Currently dead code (no caller) — fixed before it is ever wired to a fetcher. | Fail-closed `not ip.is_global` primary check (covers private/loopback/link-local/reserved/CGNAT/documentation); credential-embedded URLs rejected; port errors wrapped; IDNA + trailing-dot normalization. TOCTOU DNS-rebinding residual documented in the docstring (callers must pin validated IPs). |
| F5 | Low | `RFCLoader` followed symlinks out of the source directory (planted `rfc9999.txt → /outside` was happily indexed) and read files with no size limit (memory DoS). The existing `validate_file_path` protection was never wired in. | `load_directory` resolves every file and skips escapes outside the resolved source dir; `load_file` enforces a 10 MiB ceiling (RFCs are ≤ ~250 KiB). |
| F6 | Low | Corrupt index files crashed with raw `KeyError`/`TypeError`/`JSONDecodeError`: `BM25Index.load` (no schema/size checks), `_load_manifest` (trusted blindly for the incremental-skip decision), evaluation-set loading. | Size ceilings + schema validation with clear `ValueError` (BM25); corrupt manifest → ignored → full re-index (fail-safe direction); evaluation file size/schema checks. |
| F7 | Low | `top_k=0` slicing bugs: `arr[-0:]` is `arr[0:]` — BM25 would return the **entire index**; negative `top_k` behaved erratically in BM25/Chroma/reranker/fusion/hybrid search. | Positive-integer `top_k` validation in BM25, Chroma store, reranker, RRF fusion, hybrid search (also fixed `top_k or default` treating `0` as default). |
| F8 | Low | `LLMGenerator` silently substituted `dummy_key_for_testing` when `OPENAI_API_KEY` was unset (masked missing-secret deployments); empty API `choices` raised unhandled `IndexError`. | Missing key now raises `RuntimeError` (fail closed); empty completions fall back to context synthesis with a warning, never crash. |
| F9 | Medium–Low | Sandbox breakout / output-filter evasion: retrieved chunks and the user query were interpolated verbatim, so a chunk containing `</user_query>` or `<|im_start|>system` could break framing (indirect prompt injection). `validate_output`'s denylist missed `< script>`, `<img onerror=…>`, inline handlers. | `_neutralize_delimiters` defangs `</user_query>`, `<\|im_start\|>`, `[INST]`, ```` ```system ```` in both chunks and query. Output filter expanded (`<\s*script`, iframe/svg/math/object, `on\w+=`, `javascript:`/`data:text/html`, …) with a documented "callers must still escape output as plain text" requirement. |
| F10 | Medium | CI supply chain: `trufflesecurity/trufflehog@main` (mutable branch = arbitrary code with the repo token), mutable `@v4/@v5` action tags, no `permissions:` block (default permissive `GITHUB_TOKEN`), checkout credentials persisted into test steps. | All actions pinned to full commit SHAs (`checkout` v4 `11d5960…`, `setup-python` v5 `a26af69…`, `trufflehog` v3.99.9 `3bd2b58…`); top-level `permissions: contents: read`; `persist-credentials: false`. |
| F11 | Medium | Dependency drift: all bounds were open-ended `>=` (any future major could land unreviewed). Resolved tree included `chromadb 1.5.9` (PYSEC-2026-311, pre-auth RCE in the Chroma **server** API) and `orjson 3.13.0` (PYSEC-2026-4404 heap overflow). | Major-version caps on all direct deps; `chromadb>=0.5.0,<1.0.0` (removes CVE-2026-45829 from the tree; verified full Chroma test surface passes on 0.6.3). Orjson initially capped, then — per the follow-up above — **fully migrated to `meteorjson[orjson]`**; CI ignore list now covers only the 3 ChromaDB server advisories. |
| F12 | Low | Embedding/reranker model loading relied on library defaults for `trust_remote_code` — safe today, fragile across upgrades. | Explicit `trust_remote_code=False` passed when the installed version supports it (signature-checked, so no compatibility risk). |

### Before → after (measured)

| Surface | Before | After |
|---|---|---|
| Bandit `src/` (medium+high, CI gate) | 0 | **0** |
| Bandit `src/` (all severities) | 0 | **0** |
| Ruff `S` on `src/` + `evaluation/` | 0 | **0** |
| Secrets (tree + history) | 0 | **0** |
| pip-audit advisories (unique, installed tree) | 8 (incl. pre-auth RCE class + orjson RCE class) | **3**, all ChromaDB-server-only & unreachable in embedded-only use; orjson eliminated via meteorjson |
| pip-audit packages flagged | 2 / 124 | 1 (chromadb, ignored w/ justification) |
| Guard bypass probes | executed | **blocked** |
| Test suite | 80 tests | **107 collected** (103 passed locally; see caveat) |

## Controls verified clean (no change needed)

- No `eval`/`exec`/`subprocess`/`os.system`/unsafe `yaml.load`/`pickle`/
  `marshal`/`shell=True`/`verify=False` anywhere in `src/` (persistence is
  JSON-only by design; `torch.load` is never called directly).
- SHA-256 used for chunk IDs and incremental-index manifests; canary tokens
  via `secrets.token_hex` (CSPRNG); Chroma telemetry disabled;
  `PersistentClient` **embedded only** (no HTTP server, no `HttpClient`).
- `InputValidator.validate_file_path` correctly resolves symlinks before
  the containment check (verified dynamically) — now also enforced in the loader (F5).
- No `.env`, key, or credential files tracked; `.gitignore` already covered
  `.env`/`*.pem`/`*.key`, now extended (`.env.*`, `*.p12/*.pfx`, SSH keys).
- Chunker ReDoS probe: 302 KB adversarial text chunked in 0.01 s.

## Residual risks (accepted, documented, monitored)

1. **Unfixed upstream advisories (3, ChromaDB server only):** chromadb
   PYSEC-2026-3813/3814/3815 (Chroma *server* authorization flaws —
   unreachable: no server is run, embedded client only, invariant
   documented on `ChromaVectorStore`). Weekly scheduled `pip-audit
   --strict` in CI will turn red the moment a fix exists without an ignore
   entry; remove the pyproject caps and ignores together then.
   - **`meteorjson` fork longevity:** upstream `orjson` is *not* in the
     tree anymore (migrated — see follow-up), but the replacement fork is
     explicitly temporary: Trail of Bits commits to maintenance only
     until **2027-05-31**. Calendar a re-evaluation before then (upstream
     orjson patch, a successor fork, or re-audit of meteorjson releases
     within the `<4` pin). pip environments may also retain a *dormant*
     upstream orjson copy until `pip uninstall orjson` is run; it is never
     imported (startup finder + vector-store shim), verified by the
     `python -S` regression test.
2. **Prompt injection is mitigated, not eliminated.** Heuristic detectors
   can be paraphrased around; a poisoned document chunk can still attempt
   indirect injection. Defence rests on the sandwich architecture, canary,
   output validation, and — critically — the fact that ingestion currently
   trusts only local RFC texts. Treat any future untrusted-document
   ingestion as a hostile-content boundary.
3. **`validate_url` TOCTOU:** check-time DNS validation, if ever wired to a
   fetcher, must pin the connection to the validated IP (SNI/Host preserved).
4. **No authentication/authorization/rate-limiting exists** — this repo is a
   library/CLI with no HTTP surface. Anyone exposing it as a service must
   add authn/z, rate limiting, and output escaping in their layer.
5. **`eval` extras not audited:** `ragas`/`datasets` are neither installed by
   CI nor part of the resolver audit above. Audit them in their own
   environment before use.
6. **Local test caveat:** 4 pre-existing tests require
   `sentence-transformers` + a Hugging Face model download, unavailable in
   the audit sandbox (103/107 run locally, all passing; the 4 are expected to
   run under CI where the full `[dev]` environment installs).

## Re-running this audit

```bash
pip install bandit pip-audit ruff
bandit -r src/ -ll -ii                       # CI SAST gate
ruff check --select S src/ evaluation/       # second SAST engine
# Dependency audit = installed tree (the CI gate). Remove the dormant
# upstream orjson pip leaves behind, plus the editable stub (not on PyPI):
pip install -e ".[dev]"
pip uninstall -y orjson rfc-rag-pipeline
pip-audit --strict \
  --ignore-vuln PYSEC-2026-3813 --ignore-vuln PYSEC-2026-3814 --ignore-vuln PYSEC-2026-3815
# NOTE: resolver mode (`pip-audit .` / `-r requirements.txt`) re-resolves
# transitive deps from PyPI metadata and still lists orjson via chromadb
# even when uninstalled — it is not the installed-tree gate.
python -m pytest tests/ -q                   # includes test_security_hardening.py regressions
```
