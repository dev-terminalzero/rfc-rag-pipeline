param(
    [Parameter(Position=0, Mandatory=$true)]
    [ValidateSet("test", "lint", "format", "typecheck", "check", "clean")]
    [string]$Command
)

switch ($Command) {
    "test" {
        Write-Host "==> Running pytest..." -ForegroundColor Cyan
        python -m pytest tests/ -v --tb=short
        exit $LASTEXITCODE
    }
    "lint" {
        Write-Host "==> Running ruff linter..." -ForegroundColor Cyan
        python -m ruff check src/ tests/ evaluation/
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Write-Host "==> Running ruff format check..." -ForegroundColor Cyan
        python -m ruff format --check src/ tests/ evaluation/
        exit $LASTEXITCODE
    }
    "format" {
        Write-Host "==> Formatting code with ruff..." -ForegroundColor Cyan
        python -m ruff format src/ tests/ evaluation/
        python -m ruff check --fix src/ tests/ evaluation/
        exit $LASTEXITCODE
    }
    "typecheck" {
        Write-Host "==> Running mypy strict type checker..." -ForegroundColor Cyan
        python -m mypy src/
        exit $LASTEXITCODE
    }
    "check" {
        Write-Host "==> Running ALL pre-flight quality checks..." -ForegroundColor Yellow
        & $PSCommandPath lint
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $PSCommandPath typecheck
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $PSCommandPath test
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Write-Host "==> ALL CHECKS PASSED (99.9% Quality Gate)" -ForegroundColor Green
        exit 0
    }
    "clean" {
        Write-Host "==> Cleaning cache directories..." -ForegroundColor Cyan
        Get-ChildItem -Path . -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -Path . -Recurse -Directory -Filter ".pytest_cache" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -Path . -Recurse -Directory -Filter ".mypy_cache" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Get-ChildItem -Path . -Recurse -Directory -Filter ".ruff_cache" -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force
        Write-Host "==> Clean complete." -ForegroundColor Green
        exit 0
    }
}
