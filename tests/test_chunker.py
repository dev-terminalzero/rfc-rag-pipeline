"""Unit tests for RFC Structural Chunker across all 5 phases."""

from __future__ import annotations

import pytest

from src.ingestion.chunker import BlockType, RFCStructuralChunker
from src.ingestion.loader import Document


def make_doc(text: str, rfc_number: int = 8446) -> Document:
    return Document(
        doc_id=f"rfc-{rfc_number}",
        rfc_number=rfc_number,
        title=f"Test RFC {rfc_number}",
        authors=["E. Rescorla"],
        date="August 2018",
        raw_text=text,
        source_path=f"/test/rfc{rfc_number}.txt",
    )


SAMPLE_RFC = """1.  Introduction\n\n   This document specifies TLS 1.3.\n\n1.1.  Protocol Architecture\n\n   TLS provides end-to-end security.\n\n2.  Protocol Overview\n\n   The TLS handshake authenticates communicating parties.\n"""


SAMPLE_RFC_WITH_CODE = """1.  Handshake Message Formats\n\n   This section describes the structure of handshake messages.\n\n   The ClientHello message is the first message sent by the client.\n\n   It contains the following fields:\n\n      struct {\n          ProtocolVersion version;\n          Random random;\n          CipherSuite cipher_suites<2..2^16-2>;\n          CompressionMethod compression_methods<1..2^8-1>;\n      } ClientHello;\n\n   The ServerHello message follows the ClientHello.\n\n   It contains similar fields selected by the server:\n\n      struct {\n          ProtocolVersion version;\n          Random random;\n          CipherSuite cipher_suite;\n          CompressionMethod compression_method;\n      } ServerHello;\n\n   Additional extensions may be included in both messages.\n"""


class TestStructuralChunker:
    def test_chunking_deterministic_ids(self) -> None:
        chunker = RFCStructuralChunker()
        doc = make_doc(SAMPLE_RFC)
        run_1 = chunker.chunk(doc)
        run_2 = chunker.chunk(doc)
        assert [c.chunk_id for c in run_1] == [c.chunk_id for c in run_2]

    def test_unique_chunk_ids(self) -> None:
        chunker = RFCStructuralChunker()
        doc = make_doc(SAMPLE_RFC)
        chunks = chunker.chunk(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_section_header_prepended_to_content(self) -> None:
        chunker = RFCStructuralChunker()
        doc = make_doc(SAMPLE_RFC)
        chunks = chunker.chunk(doc)
        assert any("Section 1." in c.content for c in chunks)

    def test_empty_document_returns_empty_chunks(self) -> None:
        chunker = RFCStructuralChunker()
        doc = make_doc("")
        assert chunker.chunk(doc) == []

    def test_code_blocks_classified_correctly(self) -> None:
        """Code-heavy sections are classified as BlockType.CODE."""
        chunker = RFCStructuralChunker()
        doc = make_doc(SAMPLE_RFC_WITH_CODE)
        chunks = chunker.chunk(doc)
        assert any(c.block_type == BlockType.CODE for c in chunks)

    def test_overflow_splitting_with_sub_chunks(self) -> None:
        large_body = "\n\n".join([f"Paragraph {i}. " + ("payload " * 40) for i in range(15)])
        text = f"1.  Large Section\n\n{large_body}"
        chunker = RFCStructuralChunker(max_chunk_tokens=80)
        doc = make_doc(text)
        chunks = chunker.chunk(doc)
        assert len(chunks) > 1
        assert all("Section 1. Large Section" in c.content for c in chunks)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_boilerplate_sections_filtered(self) -> None:
        """Boilerplate sections are stripped when configured."""
        text = """1.  Introduction\n\n   This is the introduction.\n\n2.  Status of This Memo\n\n   This is an Internet Standards Track document.\n\n3.  Protocol Details\n\n   The protocol works as follows."""
        chunker = RFCStructuralChunker(strip_boilerplate=True)
        doc = make_doc(text)
        chunks = chunker.chunk(doc)
        assert not any("Status of This Memo" in c.content for c in chunks)

    def test_merge_small_child_sections(self) -> None:
        """Small subsections merge into their parents."""
        text = """1.  Main Section\n\n   This is the main section content.\n\n1.1.  Background\n\n   Some background info.\n\n1.2.  Overview\n\n   A brief overview.\n"""
        chunker = RFCStructuralChunker(max_chunk_tokens=512)
        doc = make_doc(text)
        chunks = chunker.chunk(doc)
        section_numbers = {c.section_number for c in chunks}
        assert "1.1" not in section_numbers
        assert "1.2" not in section_numbers

    def test_prose_not_misclassified_as_code(self) -> None:
        chunker = RFCStructuralChunker()
        doc = make_doc(SAMPLE_RFC)
        chunks = chunker.chunk(doc)
        assert all(c.block_type != BlockType.CODE for c in chunks)

    def test_pure_figure_block_is_code(self) -> None:
        figure = "\n".join(
            ["      ClientHello              ServerHello", "         ---------------------->"] * 6
        )
        text = f"1.  Message Flow\n\n{figure}"
        chunker = RFCStructuralChunker()
        chunks = chunker.chunk(make_doc(text))
        assert chunks[0].block_type == BlockType.CODE


class TestChunkerQualityBatch:
    """Chunker-quality batch (2026-12-26): title classification + code ceiling."""

    def test_substring_titles_are_not_misclassified(self) -> None:
        """'URI References' / 'Message Abstraction' are prose, not ref/abstract.

        Regression: substring matching classified RFC 9110 §4.1 and §6
        accordingly — under strip_references=True §4.1 would have been
        silently dropped from the index.
        """
        text = (
            "1.  Introduction\n\nIntro text here.\n\n"
            "2.  Cross-References to Registries\n\nRegistry cross reference text.\n\n"
            "3.  URI References\n\nURI reference syntax text.\n\n"
            "4.  Message Abstraction\n\nAbstraction layer text.\n\n"
            "5.  Normative References\n\n[RFC2119] normative reference entry.\n\n"
            "6.  Abstract\n\nThis document specifies things.\n"
        )
        chunker = RFCStructuralChunker(strip_references=True)
        chunks = chunker.chunk(make_doc(text))
        by_section = {c.section_number: c for c in chunks}
        assert by_section["2"].block_type == BlockType.PROSE
        assert by_section["3"].block_type == BlockType.PROSE
        assert by_section["3"].content.find("URI reference syntax") >= 0
        assert by_section["4"].block_type == BlockType.PROSE
        assert by_section["6"].block_type == BlockType.ABSTRACT
        assert "5" not in by_section  # exact Normative References still stripped

    def test_multiword_boilerplate_title_still_stripped(self) -> None:
        text = (
            "1.  Introduction\n\nIntro text here.\n\n"
            "2.  Table of Contents\n\nContents listing goes here.\n"
        )
        chunker = RFCStructuralChunker(strip_boilerplate=True)
        chunks = chunker.chunk(make_doc(text))
        assert not any("Table of Contents" in c.content for c in chunks)

    def test_code_block_preserved_under_ceiling(self) -> None:
        body = "\n".join(["    alpha beta"] * 15)  # ~45 tokens: > max 20, < ceiling 80
        text = f"1.  Code Sample\n\n{body}"
        chunker = RFCStructuralChunker(
            max_chunk_tokens=20, chunk_overlap_tokens=5, code_ceiling_multiplier=4
        )
        chunks = chunker.chunk(make_doc(text))
        assert len(chunks) == 1
        assert chunks[0].block_type == BlockType.CODE
        assert chunks[0].content.count("alpha beta") == 15

    def test_code_block_over_ceiling_splits_by_lines(self) -> None:
        body = "\n".join(["    alpha beta"] * 40)  # ~112 tokens > ceiling 80
        text = f"1.  Code Sample\n\n{body}"
        chunker = RFCStructuralChunker(
            max_chunk_tokens=20, chunk_overlap_tokens=5, code_ceiling_multiplier=4
        )
        chunks = chunker.chunk(make_doc(text))
        assert len(chunks) >= 3
        assert all(c.block_type == BlockType.CODE for c in chunks)
        total_lines = sum(c.content.count("alpha beta") for c in chunks)
        assert total_lines == 40  # nothing lost, nothing duplicated
        assert all(c.token_count <= 30 for c in chunks)

    def test_oversized_prose_paragraph_splits_by_lines(self) -> None:
        body = "\n".join(["word word"] * 40)  # one paragraph, flush-left (prose)
        text = f"1.  Long Paragraph\n\n{body}"
        chunker = RFCStructuralChunker(max_chunk_tokens=20, chunk_overlap_tokens=5)
        chunks = chunker.chunk(make_doc(text))
        assert len(chunks) > 1
        assert sum(c.content.count("word word") for c in chunks) == 40

    def test_invalid_code_ceiling_multiplier_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            RFCStructuralChunker(code_ceiling_multiplier=0)
        with pytest.raises(ValueError):
            RFCStructuralChunker(code_ceiling_multiplier=True)

    def test_config_carries_code_ceiling_multiplier(self) -> None:
        from src.config import IngestionConfig

        assert IngestionConfig().code_ceiling_multiplier == 4
        with pytest.raises(ValueError):
            IngestionConfig(code_ceiling_multiplier=0)


class TestCodeIndentThreshold:
    """Indent experiment (2026-12-26): code detection threshold parameter."""

    @staticmethod
    def _doc_with_indent(spaces: int) -> Document:
        body = "\n".join([" " * spaces + "prose text here"] * 4)
        return make_doc(f"1.  Sample Section\n\n{body}")

    def test_three_space_body_is_prose_by_default(self) -> None:
        # RFC plain-text body indent is 3 spaces; that must not read as code.
        chunks = RFCStructuralChunker().chunk(self._doc_with_indent(3))
        assert chunks[0].block_type == BlockType.PROSE

    def test_threshold_3_reproduces_previous_behavior(self) -> None:
        chunks = RFCStructuralChunker(code_min_indent=3).chunk(self._doc_with_indent(3))
        assert chunks[0].block_type == BlockType.CODE

    def test_deeper_indent_is_code_by_default(self) -> None:
        chunks = RFCStructuralChunker().chunk(self._doc_with_indent(6))
        assert chunks[0].block_type == BlockType.CODE

    def test_threshold_6_reclassifies_4_space_indent_as_prose(self) -> None:
        doc = self._doc_with_indent(4)
        assert RFCStructuralChunker().chunk(doc)[0].block_type == BlockType.CODE
        assert RFCStructuralChunker(code_min_indent=6).chunk(doc)[0].block_type == BlockType.PROSE

    def test_invalid_code_min_indent_rejected(self) -> None:
        with pytest.raises(ValueError):
            RFCStructuralChunker(code_min_indent=0)
        with pytest.raises(ValueError):
            RFCStructuralChunker(code_min_indent=True)

    def test_config_carries_code_min_indent(self) -> None:
        from src.config import IngestionConfig

        assert IngestionConfig().code_min_indent == 4
        with pytest.raises(ValueError):
            IngestionConfig(code_min_indent=0)
