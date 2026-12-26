"""
RFC Document Loader.

Loads plain-text RFC files, strips pagination boilerplate,
and extracts structured metadata (number, title, authors, date).

WHY NOT LangChain TextLoader:
- LangChain loaders are encoding-naive and metadata-blind.
- RFCs have specific boilerplate (form feeds, page numbers,
  running headers) that corrupts chunk quality if not stripped.
- We extract RFC number, title, and date for downstream
  citation and filtering.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from src.config import normalize_extensions

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Document:
    """Immutable representation of a loaded RFC document."""

    doc_id: str
    rfc_number: int
    title: str
    authors: list[str]
    date: str
    raw_text: str
    source_path: str


class RFCLoader:
    """
    Loads and cleans plain-text RFC documents.

    BOILERPLATE PATTERNS STRIPPED:
    1. Form feed characters (page break artifacts)
    2. Page number lines: [Page 12]
    3. Running headers: RFC 8446    TLS 1.3    August 2018
    4. Excess blank lines (>2 consecutive) collapsed
    """

    _FORM_FEED_RE = re.compile(r"\x0c")
    _PAGE_NUMBER_RE = re.compile(r"^\[Page \d+\]\s*$", re.MULTILINE)
    _RUNNING_HEADER_RE = re.compile(
        r"^RFC[ -]\d+[ \t]+\S.*?[ \t]+"
        r"(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)"
        r"[ \t]+\d{4}\s*$",
        re.MULTILINE,
    )
    _EXCESS_BLANK_RE = re.compile(r"\n{3,}")
    _TITLE_LABEL_RE = re.compile(r"^Title:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
    _BAD_BLOCK_START = re.compile(
        r"^(Abstract|Status of This Memo|Copyright Notice|"
        r"Table of Contents|Conventions)"
        r"|^\d+(\.\d+)*\.?\s",
        re.IGNORECASE,
    )
    _JUNK_LINE = re.compile(
        r"^(RFC[ -]\d+|STD:|BCP:|FYI:|Category:|ISSN:|Issued:|"
        r"Request for Comments|Network Working Group|"
        r"Internet Engineering Task Force|Internet-Draft|"
        r"Updates:|Obsoletes:)"
    )

    _SKIP_KEYWORDS: tuple[str, ...] = (
        "request for comments",
        "category:",
        "issn:",
        "obsoletes",
        "updates",
        "status of",
        "copyright",
        "internet standards",
        "internet engineering",
        "abstract",
        "table of contents",
        "std:",
        "bcp:",
        "fyi:",
        "editor:",
        "this memo",
    )

    # RFC texts are ~50-250 KiB. Refusing multi-megabyte inputs prevents a
    # planted huge .txt from exhausting memory (OOM) during ingestion.
    MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024

    def __init__(
        self,
        strip_boilerplate: bool = True,
        supported_extensions: tuple[str, ...] = (".txt",),
    ) -> None:
        self.strip_boilerplate = strip_boilerplate
        # Normalization is single-sourced in config (the extension list
        # normally originates from IngestionConfig.supported_extensions,
        # which the indexing pipeline forwards — previously it was dead
        # config and the loader hardcoded "*.txt").
        self.supported_extensions = normalize_extensions(supported_extensions)

    def load_directory(self, source_dir: Path) -> list[Document]:
        """Load all supported-extension RFC files from a directory.

        Each candidate is resolved (symlinks followed) and must remain
        inside the resolved source directory; a symlink planted in the
        source tree pointing outside it is skipped, not read.
        """
        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory not found: {source_dir}")

        base = source_dir.resolve()
        txt_files = sorted({p for ext in self.supported_extensions for p in base.glob(f"*{ext}")})
        if not txt_files:
            logger.warning(
                "No files with extensions %s found in %s",
                self.supported_extensions,
                source_dir,
            )
            return []

        documents: list[Document] = []
        for filepath in txt_files:
            safe_name = str(filepath.name).replace("\n", " ").replace("\r", " ")
            try:
                if not filepath.resolve().is_relative_to(base):
                    logger.warning("Skipping %s: resolves outside the source directory", safe_name)
                    continue
                doc = self.load_file(filepath)
                documents.append(doc)
                logger.info(
                    "Loaded RFC %d: %s (%d chars)",
                    doc.rfc_number,
                    doc.title,
                    len(doc.raw_text),
                )
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                logger.error("Failed to load %s: %s", safe_name, exc)
                continue

        logger.info("Loaded %d/%d RFCs", len(documents), len(txt_files))
        return documents

    def load_file(self, filepath: Path) -> Document:
        """Load and parse a single RFC text file."""
        if filepath.stat().st_size > self.MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File exceeds maximum allowed size of {self.MAX_FILE_SIZE_BYTES} bytes: "
                f"{filepath.name}"
            )
        raw_content = filepath.read_text(encoding="utf-8", errors="replace")

        rfc_number = self._extract_rfc_number(raw_content, filepath)
        title = self._extract_title(raw_content, rfc_number)
        authors = self._extract_authors(raw_content)
        date = self._extract_date(raw_content)

        cleaned = self._clean_text(raw_content) if self.strip_boilerplate else raw_content

        return Document(
            doc_id=f"rfc-{rfc_number}",
            rfc_number=rfc_number,
            title=title,
            authors=authors,
            date=date,
            raw_text=cleaned,
            source_path=str(filepath),
        )

    def _clean_text(self, text: str) -> str:
        """Strip RFC pagination boilerplate and normalize whitespace."""
        text = self._FORM_FEED_RE.sub("\n", text)
        text = self._PAGE_NUMBER_RE.sub("", text)
        text = self._RUNNING_HEADER_RE.sub("", text)
        text = self._EXCESS_BLANK_RE.sub("\n\n", text)
        return text.strip()

    def _extract_rfc_number(self, text: str, filepath: Path) -> int:
        """Extract RFC number, preferring the filename over header noise."""
        filename_match = re.search(r"rfc(\d+)", filepath.stem, re.IGNORECASE)
        if filename_match:
            return int(filename_match.group(1))

        header_zone = text[:2000]
        match = re.search(r"^RFC (\d+)\b", header_zone, re.MULTILINE)
        if match:
            return int(match.group(1))

        logger.warning("Could not extract RFC number from %s", filepath.name)
        raise ValueError(f"Unidentifiable RFC in {filepath.name}")

    def _extract_title(self, text: str, rfc_number: int) -> str:
        """Extract RFC title using block-based layout analysis."""
        header_zone = text[:3000]

        labeled = self._TITLE_LABEL_RE.search(header_zone)
        if labeled:
            return labeled.group(1).strip()

        lines = header_zone.split("\n")
        i = 0
        while i < len(lines) and lines[i].strip():
            i += 1
        while i < len(lines):
            while i < len(lines) and not lines[i].strip():
                i += 1
            block: list[str] = []
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            if not block:
                continue
            first = block[0].strip()
            if self._BAD_BLOCK_START.search(first):
                break
            if self._JUNK_LINE.search(first):
                continue
            joined = " ".join(line.strip() for line in block)
            if 5 <= len(joined) <= 160:
                return joined

        return f"RFC {rfc_number}"

    def _extract_authors(self, text: str) -> list[str]:
        """Extract author names from the RFC header right column."""
        lines = text.split("\n")[:18]
        authors: list[str] = []
        seen: set[str] = set()
        for line in lines:
            right = line.rstrip()[58:].rstrip()
            if not right:
                continue
            if re.match(
                r"^(RFC|STD|BCP|FYI|Category|ISSN|Obsoletes|Updates|"
                r"Network|IETF|Internet|Mozilla|ISRG|Harvard|Google|"
                r"Amazon|Microsoft)\b",
                right,
                re.IGNORECASE,
            ):
                continue
            name = re.sub(r",\s*Ed\.$", "", right).strip()
            if not name:
                continue
            words = name.split()
            if len(words) < 2:
                continue
            if not all(w[0].isupper() and all(c.isalnum() or c == "." for c in w) for w in words):
                continue
            if len(name) > 50:
                continue
            if name not in seen:
                seen.add(name)
                authors.append(name)
        return authors if authors else ["Unknown"]

    def _extract_date(self, text: str) -> str:
        """Extract publication date from the RFC header."""
        match = re.search(
            r"(January|February|March|April|May|June|July|"
            r"August|September|October|November|December)\s+\d{4}",
            text[:1500],
        )
        return match.group(0) if match else "Unknown"
