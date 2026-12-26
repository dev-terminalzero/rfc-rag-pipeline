"""
Grounded LLM Generation Engine with Citation Extraction.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

from openai import APIError, OpenAI

from src.config import GenerationConfig
from src.retrieval.fusion import ScoredDocument
from src.security.llm_guardrails import LLMSandbox

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 30.0
_DEFAULT_MAX_RETRIES = 3


@dataclass(frozen=True)
class GeneratedAnswer:
    query: str
    answer: str
    sources: list[ScoredDocument]
    citations: list[str]


class LLMGenerator:
    """Grounded generation client enforcing sandbox constraints.

    FAILURE CONTRACT (deliberate, do not "fix" one half without the other):
    - Missing ``OPENAI_API_KEY``: ``RuntimeError`` propagates. A missing
      key is an operator/deployment error — never papered over with a
      placeholder key or a silent fallback. Callers such as
      ``PipelineSecurityGuard`` audit this distinctly
      (``LLM_NOT_CONFIGURED``) while still failing closed for the user.
    - API errors / empty completions: degrade to extractive fallback
      synthesis from the retrieved context. The fallback still passes
      through sandbox output validation, so degraded != unguarded.
    """

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()
        self.sandbox = LLMSandbox()
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                # Fail closed: never silently substitute a placeholder key,
                # which previously masked a missing-secret deployment and
                # sent real prompts to an unauthenticated/failed call.
                raise RuntimeError(
                    "OPENAI_API_KEY environment variable is not set; "
                    "refusing to create an unauthenticated LLM client"
                )
            self._client = OpenAI(
                api_key=api_key,
                timeout=_DEFAULT_TIMEOUT,
                max_retries=_DEFAULT_MAX_RETRIES,
            )
        return self._client

    def generate(self, query: str, context_docs: list[ScoredDocument]) -> GeneratedAnswer:
        """Synthesize answer strictly from retrieved context chunks."""
        if not context_docs:
            return GeneratedAnswer(
                query=query,
                answer="No relevant context documents were found to answer this query.",
                sources=[],
                citations=[],
            )

        chunk_texts = [doc.document.content for doc in context_docs]
        messages, canary = self.sandbox.build_messages(query, chunk_texts)

        try:
            response = self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            choices = getattr(response, "choices", None) or []
            raw_output = ""
            if choices:
                raw_output = choices[0].message.content or ""
            if not raw_output:
                logger.warning("OpenAI returned an empty completion. Using fallback synthesis.")
                raise ValueError("empty completion")
        except (APIError, ValueError, IndexError, AttributeError) as exc:
            logger.warning(
                "OpenAI generation failed (%s). Using fallback synthesis.",
                str(exc).replace("\n", " ")[:200],
            )
            raw_output = f"According to RFC context:\n\n{context_docs[0].document.content[:200]}..."

        is_valid, validated_text = self.sandbox.validate_output(raw_output, canary)
        if not is_valid:
            return GeneratedAnswer(
                query=query,
                answer=validated_text,
                sources=context_docs,
                citations=[],
            )

        citations: list[str] = []
        for doc in context_docs:
            rfc_num = doc.document.metadata.get("rfc_number")
            sec_num = doc.document.metadata.get("section_number")
            if rfc_num is not None and sec_num is not None:
                citations.append(f"RFC {rfc_num} Section {sec_num}")

        return GeneratedAnswer(
            query=query,
            answer=validated_text,
            sources=context_docs,
            citations=list(dict.fromkeys(citations)),
        )
