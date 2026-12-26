# Dependency Playbook — trigger-bound upgrades

Step-by-step procedures for the two dependency actions tracked in
[`SECURITY.md`](../SECURITY.md). Neither is actionable until its trigger
fires; both notes below record the state as last verified so a future
maintainer can tell at a glance whether anything has changed. **Re-check
live status at action time — do not trust the snapshot dates.**

- **Last verified:** 2026-12-26 — neither trigger had fired:
  upstream `orjson` still at 3.13.0 with every listed advisory
  `fixed_in: []`; `meteorjson` at 3.13.0; latest ChromaDB still 1.5.9
  with PYSEC-2026-3813/3814/3815 likewise unfixed.
- **Primary install path:** `uv` (`uv sync --locked --extra dev`). The
  pip path differs in exactly one respect noted at each step (pip has no
  transitive-exclude, so it leaves a dormant upstream `orjson` copy).

## Quick status check (run for either item)

```bash
pip index versions orjson     # experimental subcommand; fallback: https://pypi.org/project/orjson/
pip index versions chromadb
```

```python
import json, urllib.request

for pkg in ("orjson", "chromadb"):
    data = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/json"))
    fixed = {
        v["id"]: v.get("fixed_in")
        for v in (data.get("vulnerabilities") or [])
        if isinstance(v, dict)
    }
    print(pkg, data["info"]["version"], fixed)
```

A trigger has fired when a relevant advisory shows a non-empty
`fixed_in` list (plus a matching changelog entry).

---

## 1. `meteorjson` successor decision — deadline 2027-05-31

Trail of Bits maintains the patched `meteorjson` fork (our drop-in
replacement for upstream `orjson`, whose five RCE-class CVEs are unfixed)
only until **2027-05-31**. Decide **before** that date; do not drift past
it silently. Re-evaluate in early 2027 at the latest.

### Step 1 — Establish upstream/fork status

- Upstream `orjson`: version > 3.13.0 **and** CVE-2026-111182,
  CVE-2026-111186, CVE-2026-111189, CVE-2026-120505, CVE-2026-120506
  (PYSEC-2026-4403..4406) marked fixed in its changelog.
- Trail of Bits: any meteorjson handoff/successor announcement
  (<https://github.com/trailofbits/meteorjson>).

### Step 2A — If upstream `orjson` patched the CVEs

1. `pyproject.toml` line 33:
   `"meteorjson[orjson]>=3.13.0,<4.0.0"` →
   `"orjson>=<first-fixed-version>,<next-major>"`.
2. `pyproject.toml` lines 78–82: remove the `[tool.uv]`
   `exclude-dependencies = ["orjson"]` entry and its comment (it exists
   only to keep upstream orjson out).
3. `src/indexing/vector_store.py` (lines 19–31): delete the whole
   `try: import meteorjson … sys.modules["orjson"] = _meteorjson …
   except ImportError` shim block.
4. **Both** CI dormant-orjson uninstall steps:
   - `.github/workflows/ci.yml` — delete the whole
     "Remove dormant upstream orjson" step (~line 65).
   - `.github/workflows/security.yml` (~line 52) — remove only the
     `orjson` token from `pip uninstall -y orjson rfc-rag-pipeline`;
     **keep** the `rfc-rag-pipeline` editable-stub removal (unrelated
     purpose: strict auditing fails on non-PyPI distributions).
5. `uv lock && uv sync --locked --extra dev`.
   ⚠️ **Do not `pip uninstall orjson` now** — upstream orjson is the real
   dependency in this branch; uninstalling it breaks ChromaDB's import.
   (The dormant-copy uninstall applies only while meteorjson is in
   place, and only on the pip path.)
6. Run the CI-exact gates (see "Gates" below); `pip-audit --strict` must
   pass with orjson now genuinely installed and audited.
7. Update `SECURITY.md`: supported-versions table (meteorjson row →
   orjson), the no-upstream-orjson invariant, and remove the deadline
   note; refresh the comments in `pyproject.toml`.
8. Commit / PR / merge in the normal flow.

### Step 2B — If a successor fork took over

Same sequence with the successor package substituted: its name/bounds in
`pyproject.toml`, and the aliasing mechanism adjusted to whatever the
successor provides (verify its PyPI extras at decision time — do not pin
from memory). Keep a `[tool.uv]` exclude **iff** upstream orjson is
still unfixed and must stay out of uv-resolved trees.

### Step 2C — If neither upstream nor successor exists

Do not let 2027-05-31 pass unrecorded. Add an explicit, dated
risk-acceptance entry to `SECURITY.md`, e.g.:

> Accepted risk (YYYY-MM-DD): meteorjson fork maintenance ended
> 2027-05-31 with no upstream fix or successor. Re-evaluate by
> YYYY-MM-DD.

Stdlib `json`/`jiter` are endpoints only if ChromaDB itself drops its
internal orjson dependency — they are **not** drop-in swaps we control
(stdlib `dumps` returns `str`, ChromaDB expects `bytes`; no NumPy
serialization — see `docs/security-audit-2026-12-26.md`).

---

## 2. ChromaDB pin bump — when a patched release lands

Today: `chromadb==0.6.3` exact pin (`pyproject.toml` line 19); the 1.x
series is excluded until CVE-2026-45829 is patched upstream. The weekly
`pip-audit` cron (`.github/workflows/security.yml`, Mondays 04:00 UTC)
fails only on **new, non-ignored** advisories — fixes to the three
ignored server CVEs (PYSEC-2026-3813/3814/3815) stay silent, so this
item needs a **periodic manual re-check** (e.g. quarterly), not just
watching for red CI.

### Step 1 — Verify the patch

`fixed_in` for PYSEC-2026-3813/3814/3815 and CVE-2026-45829 is non-empty
for some release; skim its changelog for breaking client-API changes
(the wrapper in `src/indexing/vector_store.py` isolates most of them).

### Step 2 — Bump and relock

1. `pyproject.toml` line 19: `"chromadb==0.6.3"` →
   `"chromadb>=<first-patched-version>,<next-major-after-patched>"`
   (project style: lower bound at the first verified version, capped at
   the next major — not a span that re-admits unverified releases).
2. `uv lock && uv sync --locked --extra dev`.
   On the **pip** path additionally: `pip uninstall -y orjson` (the
   dormant meteorjson-superseded copy returns with any pip install
   while §1 is unresolved).

### Step 3 — Remove the ignores

In `.github/workflows/security.yml`, delete each `--ignore-vuln` line
whose advisory is now fixed (currently lines 85–87), and update the
comment block above them that describes the pin/ignore rationale.

### Step 4 — Gates and docs

Run the gates below — `pip-audit --strict` must pass with **zero**
chromadb ignores. The vector-store integration is exercised for real by
`tests/test_model_mocks.py` and `tests/test_pipeline.py`. Then update
the ChromaDB row in `SECURITY.md` (pin → range, drop the 1.x-excluded
note) and ship via the normal PR flow.

---

## Gates (CI-exact commands)

```bash
python -m pytest tests/ -q -m "not needs_model_download"  # local subset, no model downloads
python -m pytest tests/ -q                                # full suite (CI runs this; downloads models locally)
python -m ruff check src/ tests/ evaluation/
python -m ruff format --check src/ tests/ evaluation/
python -m mypy src/
pip-audit --strict        # installed-tree/environment mode — never `-r` resolver mode (see security.yml)
```

Notes that bite if forgotten:

- After any dependency change: `uv lock` and commit `uv.lock`
  (CI runs `uv lock --check`).
- `ruff check .` is **not** the gated command — use the scoped
  `src/ tests/ evaluation/` form above.

## Quick reference

| Item | Act when | Trigger type |
|---|---|---|
| `meteorjson` successor decision | Before **2027-05-31** (start early 2027) | Calendar date |
| ChromaDB pin bump | First patched release appears on PyPI | Manual re-check (quarterly) + CI failure on any *new* advisory |
