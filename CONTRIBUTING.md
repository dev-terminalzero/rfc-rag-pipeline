# Contributing

## Setup

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e ".[dev]"

## Before submitting

    .\run.ps1 format
    .\run.ps1 check

All three gates (ruff, mypy strict, pytest) must pass. No exceptions.

## Code style

- Type annotations on all function signatures. mypy runs in strict mode.
- No bare `except Exception`. Catch specific exception types.
- No `pickle`, `yaml.load`, `marshal`, `dill`, or `joblib` for persistence.
  JSON with explicit constructors only.
- No `subprocess(..., shell=True)`.
- No raw SQL string interpolation. Use parameterized queries.
- No live network calls in tests. Mock external services, use `tmp_path`.
- Pin dependency versions in `pyproject.toml`.

## Project layout

Source lives in `src/`. Tests mirror the source tree in `tests/`.
Configuration is in `src/config.py` as frozen dataclasses — do not mutate
config objects at runtime; use `dataclasses.replace()`.

## Adding a new component

1. Create the module under the appropriate `src/` subpackage.
2. Write tests in `tests/` that exercise the public interface.
3. Run `.\run.ps1 check` and fix any failures.
4. Update `README.md` if the component changes the public API or
   adds a new dependency.

## Security

This project handles user queries that are passed to an LLM. Every
input/output boundary must go through `src/security/`. Do not add
code paths that bypass `PipelineGuard`, `InputValidator`, or
`LLMSandbox`.

## Commit messages

Use conventional commits: `feat:`, `fix:`, `docs:`, `refactor:`,
`test:`, `chore:`. Keep the first line under 72 characters.