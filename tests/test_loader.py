"""Unit tests for RFC Document Loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ingestion.loader import Document, RFCLoader


@pytest.fixture
def loader() -> RFCLoader:
    return RFCLoader(strip_boilerplate=True)


@pytest.fixture
def sample_rfc_text() -> str:
    return (
        "RFC 8446\n"
        "\n"
        "The Transport Layer Security (TLS) Protocol Version 1.3\n"
        "\n"
        "Eric Rescorla\n"
        "Mozilla\n"
        "\n"
        "August 2018\n"
        "\n"
        "1.  Introduction\n"
        "\n"
        "   This document specifies TLS 1.3.\n"
        "\n"
        "[Page 1]\n"
        "\x0c"
        "RFC 8446    TLS 1.3    August 2018\n"
        "\n"
        "2.  Conventions\n"
        "\n"
        "   The key words MUST and MUST NOT are used.\n"
    )


@pytest.fixture
def sample_rfc_file(tmp_path: Path, sample_rfc_text: str) -> Path:
    filepath = tmp_path / "rfc8446.txt"
    filepath.write_text(sample_rfc_text, encoding="utf-8")
    return filepath


class TestDocumentModel:
    def test_document_is_immutable(self) -> None:
        doc = Document(
            doc_id="rfc-8446",
            rfc_number=8446,
            title="TLS 1.3",
            authors=["Eric Rescorla"],
            date="August 2018",
            raw_text="test",
            source_path="/test/rfc8446.txt",
        )
        with pytest.raises(AttributeError):
            doc.title = "Modified"  # type: ignore[misc]


class TestRFCLoader:
    def test_load_single_file(self, loader: RFCLoader, sample_rfc_file: Path) -> None:
        doc = loader.load_file(sample_rfc_file)
        assert doc.rfc_number == 8446
        assert doc.doc_id == "rfc-8446"
        assert "TLS" in doc.title
        assert doc.date == "August 2018"

    def test_boilerplate_stripped(self, loader: RFCLoader, sample_rfc_file: Path) -> None:
        doc = loader.load_file(sample_rfc_file)
        assert "[Page 1]" not in doc.raw_text
        assert "\x0c" not in doc.raw_text
        assert "RFC 8446    TLS 1.3    August 2018" not in doc.raw_text

    def test_boilerplate_preserved_when_disabled(self, sample_rfc_file: Path) -> None:
        raw_loader = RFCLoader(strip_boilerplate=False)
        doc = raw_loader.load_file(sample_rfc_file)
        assert "[Page 1]" in doc.raw_text

    def test_load_directory(self, loader: RFCLoader, tmp_path: Path, sample_rfc_text: str) -> None:
        (tmp_path / "rfc8446.txt").write_text(sample_rfc_text)
        (tmp_path / "rfc9110.txt").write_text(sample_rfc_text)
        docs = loader.load_directory(tmp_path)
        assert len(docs) == 2

    def test_load_empty_directory(self, loader: RFCLoader, tmp_path: Path) -> None:
        docs = loader.load_directory(tmp_path)
        assert docs == []

    def test_load_nonexistent_directory(self, loader: RFCLoader) -> None:
        with pytest.raises(FileNotFoundError):
            loader.load_directory(Path("/nonexistent/path"))

    def test_rfc_number_from_filename(self, loader: RFCLoader, tmp_path: Path) -> None:
        filepath = tmp_path / "rfc9110.txt"
        filepath.write_text("Some content without RFC header", encoding="utf-8")
        doc = loader.load_file(filepath)
        assert doc.rfc_number == 9110

    def test_rfc_number_filename_precedence(self, loader: RFCLoader, tmp_path: Path) -> None:
        filepath = tmp_path / "rfc8446.txt"
        filepath.write_text("Obsoletes: 5077, 5246\n\nTLS stuff", encoding="utf-8")
        doc = loader.load_file(filepath)
        assert doc.rfc_number == 8446

    def test_rfc_number_raises_on_unidentifiable(self, loader: RFCLoader, tmp_path: Path) -> None:
        filepath = tmp_path / "unknown.txt"
        filepath.write_text("No RFC here anywhere", encoding="utf-8")
        with pytest.raises(ValueError):
            loader.load_file(filepath)
