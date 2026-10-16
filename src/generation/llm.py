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
    """Grounded generation client enforcing sandbox constraints."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()
        self.sandbox = LLMSandbox()
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            api_key = os.environ.get("OPENAI_API_KEY", "dummy_key_for_testing")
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
            raw_output = response.choices[0].message.content or ""
        except APIError as exc:
            logger.warning(
                "OpenAI API call failed after retries (%s). Using fallback synthesis.",
                exc,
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
