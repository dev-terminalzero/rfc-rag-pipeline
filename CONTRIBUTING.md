# Contributing

## Setup

```bash
python -m venv .venv
# Windows (PowerShell):  .\.venv\Scripts\Activate.ps1
# Linux/macOS:           source .venv/bin/activate
pip install -e ".[dev]"
```

## Before submitting

```bash
python -m ruff check src/ tests/ evaluation/
python -m ruff format src/ tests/ evaluation/
python -m mypy src/
python -m pytest tests/ -q -m "not needs_model_download"
```

Windows contributors can run the same gates via `.\run.ps1 format` and `.\run.ps1 check`.

All gates (ruff lint + format check, mypy strict, pytest, bandit) must pass. No exceptions.

## Code style

- Type annotations on all function signatures. mypy runs in strict mode.
- No bare `except Exception`. Catch specific exception types.
- No `pickle`, `yaml.load`, `marshal`, `dill`, or `joblib` for persistence.
  JSON with explicit constructors only.
- No `subprocess(..., shell=True)`.
- No raw SQL string interpolation. Use parameterized queries.
- No live network calls in tests. Mock external services, use `tmp_path`.
- Pin dependency versions in `pyproject.toml`.
- Config dataclasses validate invariants in `__post_init__`; reject
  nonsense values (non-positive top-k, overlap >= chunk size, …) at
  construction time.

## Project layout

Source lives in `src/`. Tests live in a flat `tests/` directory (named by
component, e.g. `test_chunker.py`, `test_retrieval.py` — not a mirror of
the source tree). Configuration is in `src/config.py` as frozen dataclasses —
do not mutate config objects at runtime; use `dataclasses.replace()`.

## Adding a new component

1. Create the module under the appropriate `src/` subpackage.
2. Write tests in `tests/` that exercise the public interface.
3. Run the quality gates above and fix any failures.
4. Update `README.md` if the component changes the public API or
   adds a new dependency.

## Security

This project handles user queries that are passed to an LLM. Every
input/output boundary must go through `src/security/`. Do not add
code paths that bypass `PipelineSecurityGuard`, `InputValidator`, or
`LLMSandbox`. See `SECURITY.md` for reporting and dependency policy.

## Commit messages

Use conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`,
`test:`, `chore:`. Keep the first line under 72 characters.
