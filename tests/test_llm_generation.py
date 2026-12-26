"""Unit tests for LLMGenerator with a fake OpenAI client.

Previously src/generation/llm.py had ~52% coverage: the citation,
fallback-synthesis, and output-blocking paths were entirely untested.
These tests inject a stub client (no network, no real API key).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from src.generation.llm import LLMGenerator
from src.retrieval.fusion import RetrievedDocument, ScoredDocument


def _doc(content: str, rfc_number: int, section_number: str) -> ScoredDocument:
    return ScoredDocument(
        RetrievedDocument(
            doc_id=f"rfc{rfc_number}-{section_number}",
            content=content,
            metadata={"rfc_number": rfc_number, "section_number": section_number},
        ),
        score=1.0,
    )


def _generator_returning(content: str) -> LLMGenerator:
    def create(**kwargs: Any) -> Any:
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    generator = LLMGenerator()
    generator._client = SimpleNamespace(  # type: ignore[attr-defined]
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        )
    )
    return generator


class TestLLMGenerator:
    def test_no_context_returns_insufficient_context_answer(self) -> None:
        generator = _generator_returning("should not be used")
        answer = generator.generate("anything?", [])
        assert "No relevant context" in answer.answer
        assert answer.sources == []
        assert answer.citations == []

    def test_citations_extracted_and_deduplicated(self) -> None:
        generator = _generator_returning("The handshake uses ephemeral keys.")
        docs = [
            _doc("Ephemeral key exchange is required.", 8446, "2"),
            _doc("Duplicate section content.", 8446, "2"),
            _doc("HelloRetryRequest handling.", 8446, "4"),
        ]
        answer = generator.generate("How is forward secrecy achieved?", docs)
        assert answer.answer == "The handshake uses ephemeral keys."
        assert answer.citations == ["RFC 8446 Section 2", "RFC 8446 Section 4"]

    def test_empty_completion_falls_back_to_context_synthesis(self) -> None:
        def create(**kwargs: Any) -> Any:
            return SimpleNamespace(choices=[])

        generator = LLMGenerator()
        generator._client = SimpleNamespace(  # type: ignore[attr-defined]
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        docs = [_doc("The supported groups are secp256r1 and x25519.", 8446, "4")]
        answer = generator.generate("Which groups are supported?", docs)
        assert answer.answer.startswith("According to RFC context:")
        assert "secp256r1" in answer.answer

    def test_dangerous_output_is_blocked_without_citations(self) -> None:
        generator = _generator_returning("<script>alert(1)</script>")
        docs = [_doc("Context.", 8446, "2")]
        answer = generator.generate("q?", docs)
        assert answer.answer == "Output contained disallowed executable patterns."
        assert answer.citations == []

    def test_missing_api_key_fails_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        generator = LLMGenerator()
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            generator.generate("q?", [_doc("Context.", 8446, "2")])
