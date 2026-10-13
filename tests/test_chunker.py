"""Unit tests for RFC Structural Chunker across all 5 phases."""

from __future__ import annotations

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
