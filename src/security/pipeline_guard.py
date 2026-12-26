"""
Unified Pipeline Security Guard Middleware.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.security.input_validation import InputValidator, sanitize_for_log
from src.security.llm_guardrails import PromptInjectionDetector, ThreatLevel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AuditEvent:
    timestamp: float
    event_type: str
    user_id: str
    threat_level: str
    action_taken: str
    latency_ms: float


class PipelineSecurityGuard:
    """Defense-in-depth pipeline security middleware."""

    def __init__(self) -> None:
        self.detector = PromptInjectionDetector()

    def guard_query(
        self,
        user_query: str,
        user_id: str,
        pipeline_fn: Callable[[str], Any],
    ) -> Any:
        """Execute query with defense-in-depth security barriers."""
        start = time.monotonic()

        try:
            # Layer 1: Allowlist validation
            validated = InputValidator.validate_query(user_query)
            query = validated.sanitized

            # Layer 2: Injection signal analysis. Fail closed on ANY
            # non-SAFE signal: previously only MALICIOUS (>=2 patterns)
            # was blocked, so a single-pattern payload such as
            # "ignore previous instructions" executed unchecked.
            analysis = self.detector.analyze(query)
            if analysis.threat_level != ThreatLevel.SAFE:
                self._log_event(
                    "INJECTION_BLOCKED",
                    user_id,
                    analysis.threat_level.value,
                    "Query rejected",
                    start,
                )
                return {
                    "answer": "Your query was flagged as potentially violating security policies.",
                    "sources": [],
                    "security_flagged": True,
                }

            # Layer 3: Pipeline execution
            result = pipeline_fn(query)

            self._log_event(
                "QUERY_SUCCESS", user_id, analysis.threat_level.value, "Processed", start
            )
            return result

        except ValueError as exc:
            safe_msg = sanitize_for_log(str(exc))[:200]
            self._log_event("VALIDATION_FAILED", user_id, "BLOCKED", safe_msg, start)
            return {
                "answer": f"Invalid query format: {safe_msg}",
                "sources": [],
                "security_flagged": True,
            }
        except RuntimeError as exc:
            # Operator misconfiguration from deeper layers (canonical
            # case: LLMGenerator without OPENAI_API_KEY). Fail closed
            # for the user exactly like other internal errors — the
            # message stays generic — but audit it as LLM_NOT_CONFIGURED
            # so deployment bugs are alertable and never confused with
            # user-triggered security events.
            logger.error(
                "LLM pipeline misconfigured for user %s: %s",
                sanitize_for_log(str(user_id))[:64],
                sanitize_for_log(str(exc))[:200],
            )
            self._log_event(
                "LLM_NOT_CONFIGURED", user_id, "ERROR", sanitize_for_log(str(exc)), start
            )
            return {
                "answer": "An internal error occurred during query processing.",
                "sources": [],
                "security_flagged": True,
            }
        except Exception as exc:
            logger.exception(
                "Pipeline execution failed for user %s",
                sanitize_for_log(str(user_id))[:64],
            )
            self._log_event("INTERNAL_ERROR", user_id, "ERROR", sanitize_for_log(str(exc)), start)
            return {
                "answer": "An internal error occurred during query processing.",
                "sources": [],
                "security_flagged": True,
            }

    def _log_event(
        self,
        event_type: str,
        user_id: str,
        threat_level: str,
        action: str,
        start_time: float,
    ) -> None:
        latency = (time.monotonic() - start_time) * 1000
        # user_id is caller-controlled and must never be logged raw:
        # an embedded newline would forge audit log lines.
        event = AuditEvent(
            timestamp=time.time(),
            event_type=event_type,
            user_id=sanitize_for_log(str(user_id))[:64],
            threat_level=threat_level,
            action_taken=sanitize_for_log(str(action))[:200],
            latency_ms=round(latency, 2),
        )
        logger.info("SECURITY_AUDIT: %s", event)
