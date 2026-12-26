# Security Policy

## Reporting a vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Use GitHub's private vulnerability reporting for this repository
(**Security → Report a vulnerability**, i.e.
<https://github.com/dev-terminalzero/rfc-rag-pipeline/security/advisories/new>),
or contact the maintainers through GitHub. Include:

- a description of the issue and affected component(s) in `src/`,
- steps to reproduce (proof-of-concept input/code where possible),
- the version/commit you tested and your Python/dependency versions
  (`pip freeze` output, redacting any secrets).

We aim to acknowledge reports within a few days and to credit reporters in
the fix commit/release notes unless they prefer to remain anonymous.
This is a small project maintained on a best-effort basis; there is no
formal SLA or bug-bounty program.

## Supported versions

Only the `main` branch (and the latest release) receives security fixes.
There is no separate maintenance branch.

| Component | Supported / pinned | Notes |
|---|---|---|
| `chromadb` | `==0.6.3` (exact pin) | Verified 2026-12-26 as the latest 0.x on PyPI. The 1.x series is excluded until CVE-2026-45829 ("ChromaToast", CVSS 10.0 pre-auth RCE in the ChromaDB **server** API) is patched upstream. This project uses the embedded `PersistentClient` only and never runs a ChromaDB server. Bump explicitly after `pip-audit` + full test suite. |
| `meteorjson` | `>=3.13.0,<4` (Trail of Bits fork) | Upstream `orjson` has five unfixed, RCE-class CVEs (CVE-2026-111182, CVE-2026-111186, CVE-2026-111189, CVE-2026-120505, CVE-2026-120506) and is **prohibited** in this project: do not install it, and do not import it. `meteorjson[orjson]` provides the patched drop-in; uv resolution excludes orjson via `[tool.uv]`. **Trail of Bits maintains the fork only until 2027-05-31** — re-evaluate (upstream fix, successor, stdlib `json`, or `jiter`) before that date. |
| All other direct deps | major-version capped in `pyproject.toml` | Bumps are deliberate, after `pip-audit` + tests. |

## Dependency & runtime invariants (enforced in CI)

- **No upstream `orjson`** in the installed tree. CI uninstalls the dormant
  copy pip leaves behind (ChromaDB depends on it) and the strict
  `pip-audit` installed-tree gate **fails** if it reappears. At runtime,
  `import orjson` resolves to `meteorjson` via the compatibility extra's
  startup finder, plus an explicit `sys.modules` pin in
  `src/indexing/vector_store.py` (covers `python -S`).
  Right after a pip install/refresh, run `pip uninstall orjson` yourself.
- **ChromaDB is embedded-only.** Never expose this project's ChromaDB as
  an HTTP server; the server-side advisories (PYSEC-2026-3813/3814/3815,
  CVE-2026-45829) are the only pip-audit ignores, justified by that usage.
- **Locked resolution:** `uv.lock` (committed) freezes the full transitive
  tree on top of the direct-dependency ranges in `pyproject.toml`. CI runs
  `uv lock --check`, so dependency changes without a relock fail the build.
  After changing dependencies run `uv lock` and commit the updated lockfile.
- **Weekly `pip-audit --strict`** (scheduled workflow, Mondays 04:00 UTC)
  plus Bandit SAST and TruffleHog secret scanning on every PR. New
  advisories fail CI — ignored IDs are removed as soon as fixes land.

## Audit history

- [`docs/security-audit-2026-12-26.md`](docs/security-audit-2026-12-26.md) —
  full findings register, fixes, residual risks, external-review
  verification, and re-run instructions. Start there before re-auditing.
- [`docs/dependency-playbook.md`](docs/dependency-playbook.md) — step-by-step
  procedures for the two trigger-bound dependency actions above (the
  `meteorjson` successor decision before 2027-05-31, and the ChromaDB pin
  bump when a patched release lands).
- Defense-in-depth design rationale: [`docs/adr/0004-defense-in-depth-security.md`](docs/adr/0004-defense-in-depth-security.md).

## Out of scope / deployment responsibilities

This repository is a library/CLI, not a hosted service: it contains no
HTTP server, authentication, authorization, or rate limiting. If you embed
it in a service, you own transport security, authentication, rate/cost
limiting, and escaping LLM output as plain text before rendering it as
HTML. Prompt-injection mitigations in `src/security/` are defense-in-depth
signals, not a guarantee — treat retrieved document content as untrusted.
