# ADR 0004: Defense-in-Depth Security Architecture

## Status
Accepted

## Context
LLM applications are vulnerable to prompt injection, system prompt extraction, data poisoning, SSRF, and path traversal attacks. Relying on heuristic prompt filtering alone is ineffective against adversarial evasion.

## Decision
We implemented **Layered Defense-in-Depth Security**:
1. **Input Layer**: Reject-by-default allowlist regex schema validator, path traversal guards, and SSRF validation with DNS resolution checks.
2. **LLM Sandboxing**: Input-output sandwich architecture wrapping untrusted context in explicit XML/markdown boundaries.
3. **Canary Token Verification**: Dynamically generated CSPRNG tokens (`secrets.token_hex(8)`) placed exclusively in the top system guardrail to detect prompt extraction.
4. **Pipeline Guard**: Fail-closed middleware with sanitized structured audit logging.

## Consequences
- **Positive**: Multi-layer defense prevents single-point security failures; eliminates prompt extraction leaks.
- **Positive**: Zero unvalidated input touches the generation engine.
- **Trade-off**: Slight overhead from input validation and post-generation inspection passes.