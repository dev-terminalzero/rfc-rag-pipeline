"""RFC Structural Chunker.

5-Phase structural chunking algorithm designed for RFC technical documents:
Phase 1: SECTION PARSING    - Hierarchical numbering detection
Phase 2: BLOCK CLASSIFY    - Prose, Code, Boilerplate, References
Phase 3: HIERARCHICAL MERGE- Bottom-up collapse of tiny child sections
Phase 4: OVERFLOW SPLIT    - Paragraph-boundary splitting with overlap
Phase 5: METADATA ENRICH   - Deterministic SHA-256 IDs and provenance
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

from src.ingestion.loader import Document

logger = logging.getLogger(__name__)


class BlockType(Enum):
    """Classification of document structural blocks."""

    PROSE = "prose"
    CODE = "code"
    BOILERPLATE = "boilerplate"
    REFERENCE = "reference"
    ABSTRACT = "abstract"


@dataclass
class Section:
    """Intermediate representation of an RFC section."""

    number: str
    title: str
    level: int
    body: str
    block_type: BlockType = BlockType.PROSE
    children: list[Section] = field(default_factory=list)
    parent_number: str | None = None

    @property
    def full_header(self) -> str:
        if self.number:
            return f"Section {self.number}. {self.title}"
        return self.title

    @property
    def full_text(self) -> str:
        return f"{self.full_header}\n\n{self.body}".strip()


@dataclass(frozen=True)
class Chunk:
    """A retrieval-ready chunk with complete provenance metadata."""

    chunk_id: str
    doc_id: str
    content: str
    section_number: str
    section_title: str
    parent_section: str | None
    block_type: BlockType
    chunk_index: int
    total_chunks_in_section: int
    rfc_number: int
    rfc_title: str
    token_count: int


class TokenCounter(Protocol):
    """Protocol for pluggable token estimation strategies."""

    def count(self, text: str) -> int: ...


class ApproximateTokenCounter:
    """Fast token approximation: ~1 word = 1.33 tokens (0.75 words/token)."""

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, int(len(text.split()) / 0.75))


class RFCStructuralChunker:
    """5-Phase structural chunker for RFC protocol specifications."""

    _SECTION_HEADER_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s{1,}(.+)$", re.MULTILINE)
    _CODE_LINE_RE = re.compile(r"^ {3,}\S")

    _BOILERPLATE_TITLES = frozenset(
        {
            "status of this memo",
            "copyright notice",
            "table of contents",
            "authors addresses",
            "authors' addresses",
            "author's address",
            # NOTE: "iana considerations" is deliberately NOT boilerplate.
            # In protocol RFCs (e.g. RFC 9110) it is a normative section
            # defining registries/values a reader may legitimately query;
            # classifying it as boilerplate silently dropped it from the
            # index under the default strip_boilerplate=True.
            "acknowledgements",
            "acknowledgments",
            "contributors",
        }
    )

    _REFERENCE_TITLES = frozenset(
        {
            "normative references",
            "informative references",
            "references",
        }
    )

    def __init__(
        self,
        max_chunk_tokens: int = 512,
        chunk_overlap_tokens: int = 64,
        strip_boilerplate: bool = True,
        strip_references: bool = False,
        preserve_code_blocks: bool = True,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if (
            not isinstance(max_chunk_tokens, int)
            or isinstance(max_chunk_tokens, bool)
            or max_chunk_tokens < 1
        ):
            raise ValueError("max_chunk_tokens must be a positive integer")
        if (
            not isinstance(chunk_overlap_tokens, int)
            or isinstance(chunk_overlap_tokens, bool)
            or not 0 <= chunk_overlap_tokens < max_chunk_tokens
        ):
            raise ValueError("chunk_overlap_tokens must satisfy 0 <= overlap < max_chunk_tokens")
        self.max_chunk_tokens = max_chunk_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.strip_boilerplate = strip_boilerplate
        self.strip_references = strip_references
        self.preserve_code_blocks = preserve_code_blocks
        self.token_counter = token_counter or ApproximateTokenCounter()

    def chunk(self, document: Document) -> list[Chunk]:
        """Execute the 5-phase chunking pipeline."""
        if not document.raw_text.strip():
            return []

        sections = self._parse_sections(document.raw_text)
        sections = self._classify_blocks(sections)
        sections = self._filter_sections(sections)
        sections = self._merge_small_sections(sections)
        raw_chunks = self._split_large_sections(sections)
        return self._enrich_metadata(raw_chunks, document)

    def _parse_sections(self, text: str) -> list[Section]:
        """Phase 1: Parse structural headers and build flat section list."""
        headers = list(self._SECTION_HEADER_RE.finditer(text))
        if not headers:
            return [Section(number="", title="Full Document", level=0, body=text.strip())]

        sections: list[Section] = []
        preamble = text[: headers[0].start()].strip()
        if preamble:
            sections.extend(self._split_front_matter(preamble))

        for i, match in enumerate(headers):
            number = match.group(1)
            title = match.group(2).strip()
            level = number.count(".") + 1
            body_start = match.end()
            body_end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
            body = text[body_start:body_end].strip()

            parent_number = number.rsplit(".", 1)[0] if "." in number else None
            sections.append(
                Section(
                    number=number,
                    title=title,
                    level=level,
                    body=body,
                    parent_number=parent_number,
                )
            )
        return sections

    def _split_front_matter(self, preamble: str) -> list[Section]:
        """Split unnumbered RFC front matter into recognizable blocks.

        Real RFCs place 'Status of This Memo', 'Copyright Notice', 'Abstract'
        and the Table of Contents BEFORE any numbered section. These carry no
        section number, so the main header regex never sees them. We detect
        them as standalone title lines (short, non-indented, non-empty line
        surrounded by blank lines) and emit each as its own Section so that
        Phase 2 classification and Phase 2.5 filtering can act on them.
        """
        # A front-matter title is a short, flush-left, non-indented line that
        # starts at column 0, is followed by a blank line, and is not a
        # continuation of the paragraph above it.
        fm_title_re = re.compile(
            r"^(?P<title>[A-Z][A-Za-z' ()\-]{2,60})[ \t]*\n\n(?P<body>(?:[^ ].*\n| *\n)*)",
            re.MULTILINE,
        )
        matches = list(fm_title_re.finditer(preamble))
        recognized = self._BOILERPLATE_TITLES | self._REFERENCE_TITLES | {"abstract"}

        blocks: list[Section] = []
        covered_spans: list[tuple[int, int]] = []

        for m in matches:
            title = m.group("title").strip()
            if title.lower() not in recognized:
                continue
            covered_spans.append((m.start(), m.end()))
            blocks.append(
                Section(
                    number="",
                    title=title,
                    level=0,
                    body=m.group("body").strip(),
                )
            )

        if not blocks:
            if self.token_counter.count(preamble) > 10:
                return [
                    Section(
                        number="0",
                        title="Preamble",
                        level=0,
                        body=preamble,
                        block_type=BlockType.ABSTRACT,
                    )
                ]
            return []

        # Anything NOT covered by a recognized front-matter block stays as
        # generic preamble (headers, page banners, abstract, etc.).
        residual_parts: list[str] = []
        cursor = 0
        for start, end in sorted(covered_spans):
            chunk = preamble[cursor:start].strip()
            if chunk:
                residual_parts.append(chunk)
            cursor = max(cursor, end)
        tail = preamble[cursor:].strip()
        if tail:
            residual_parts.append(tail)

        residual = "\n\n".join(residual_parts).strip()
        out: list[Section] = []
        if residual and self.token_counter.count(residual) > 10:
            out.append(
                Section(
                    number="0",
                    title="Preamble",
                    level=0,
                    body=residual,
                    block_type=BlockType.ABSTRACT,
                )
            )
        out.extend(blocks)
        return out

    def _classify_blocks(self, sections: list[Section]) -> list[Section]:
        """Phase 2: Categorize content blocks by structural role."""
        for section in sections:
            title_lower = section.title.lower().strip()
            if any(bt in title_lower for bt in self._BOILERPLATE_TITLES):
                section.block_type = BlockType.BOILERPLATE
            elif any(rt in title_lower for rt in self._REFERENCE_TITLES):
                section.block_type = BlockType.REFERENCE
            elif "abstract" in title_lower:
                section.block_type = BlockType.ABSTRACT
            elif self._is_code_heavy(section.body):
                section.block_type = BlockType.CODE
            else:
                section.block_type = BlockType.PROSE
        return sections

    def _is_code_heavy(self, text: str) -> bool:
        lines = [l for l in text.split("\n") if l.strip()]
        if not lines:
            return False
        indented = sum(1 for l in lines if self._CODE_LINE_RE.match(l))
        return (indented / len(lines)) > 0.6

    def _filter_sections(self, sections: list[Section]) -> list[Section]:
        filtered: list[Section] = []
        for s in sections:
            if self.strip_boilerplate and s.block_type == BlockType.BOILERPLATE:
                continue
            if self.strip_references and s.block_type == BlockType.REFERENCE:
                continue
            filtered.append(s)
        return filtered

    def _merge_small_sections(self, sections: list[Section]) -> list[Section]:
        """Phase 3: Bottom-up hierarchical merge of small child sections."""
        if not sections:
            return sections

        section_map = {s.number: s for s in sections if s.number}
        parent_to_children: dict[str, list[Section]] = {}
        for s in sections:
            if s.parent_number and s.parent_number in section_map:
                parent_to_children.setdefault(s.parent_number, []).append(s)

        merged_numbers: set[str] = set()
        for parent_num, children in parent_to_children.items():
            parent = section_map.get(parent_num)
            if not parent:
                continue

            combined_text = (
                parent.body + "\n\n" + "\n\n".join(f"{c.full_header}\n\n{c.body}" for c in children)
            )
            if self.token_counter.count(combined_text) <= self.max_chunk_tokens:
                parent.body = combined_text
                merged_numbers.update(c.number for c in children)

        return [s for s in sections if s.number not in merged_numbers]

    def _split_large_sections(self, sections: list[Section]) -> list[dict[str, object]]:
        """Phase 4: Split sections exceeding token limit on paragraph boundaries."""
        raw_chunks: list[dict[str, object]] = []

        for section in sections:
            tokens = self.token_counter.count(section.full_text)
            if tokens <= self.max_chunk_tokens or (
                self.preserve_code_blocks and section.block_type == BlockType.CODE
            ):
                raw_chunks.append(
                    {
                        "content": section.full_text,
                        "section_number": section.number,
                        "section_title": section.title,
                        "parent_section": section.parent_number,
                        "block_type": section.block_type,
                    }
                )
                continue

            paragraphs = re.split(r"\n{2,}", section.body)
            header = section.full_header
            header_tokens = self.token_counter.count(header)

            current_paras: list[str] = []
            current_tokens = header_tokens

            for para in paragraphs:
                p_tokens = self.token_counter.count(para)
                if p_tokens + header_tokens > self.max_chunk_tokens:
                    if current_paras:
                        raw_chunks.append(self._build_sub_chunk(header, current_paras, section))
                        current_paras = []
                        current_tokens = header_tokens
                    raw_chunks.append(self._build_sub_chunk(header, [para], section))
                    continue

                if current_tokens + p_tokens > self.max_chunk_tokens:
                    raw_chunks.append(self._build_sub_chunk(header, current_paras, section))
                    overlap = self._compute_overlap(current_paras)
                    current_paras = [overlap] if overlap else []
                    current_tokens = header_tokens + self.token_counter.count(overlap)

                current_paras.append(para)
                current_tokens += p_tokens

            if current_paras:
                raw_chunks.append(self._build_sub_chunk(header, current_paras, section))
        return raw_chunks

    def _build_sub_chunk(
        self, header: str, paragraphs: list[str], section: Section
    ) -> dict[str, object]:
        body = "\n\n".join(paragraphs).strip()
        content = f"{header}\n\n{body}".strip()
        return {
            "content": content,
            "section_number": section.number,
            "section_title": section.title,
            "parent_section": section.parent_number,
            "block_type": section.block_type,
        }

    def _compute_overlap(self, paragraphs: list[str]) -> str:
        if not paragraphs:
            return ""
        overlap_parts: list[str] = []
        tokens = 0
        for p in reversed(paragraphs):
            p_tokens = self.token_counter.count(p)
            if tokens + p_tokens > self.chunk_overlap_tokens:
                break
            overlap_parts.insert(0, p)
            tokens += p_tokens
        return "\n\n".join(overlap_parts)

    def _enrich_metadata(
        self, raw_chunks: list[dict[str, object]], document: Document
    ) -> list[Chunk]:
        """Phase 5: Construct immutable Chunk records with deterministic IDs."""
        counts: dict[str, int] = {}
        for rc in raw_chunks:
            num = str(rc["section_number"])
            counts[num] = counts.get(num, 0) + 1

        indices: dict[str, int] = {}
        chunks: list[Chunk] = []

        for rc in raw_chunks:
            num = str(rc["section_number"])
            idx = indices.get(num, 0)
            indices[num] = idx + 1

            content = str(rc["content"])
            id_input = f"{document.doc_id}::{num}::{idx}"
            chunk_id = hashlib.sha256(id_input.encode("utf-8")).hexdigest()[:16]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    content=content,
                    section_number=num,
                    section_title=str(rc["section_title"]),
                    parent_section=(str(rc["parent_section"]) if rc["parent_section"] else None),
                    block_type=BlockType(rc["block_type"]),
                    chunk_index=idx,
                    total_chunks_in_section=counts[num],
                    rfc_number=document.rfc_number,
                    rfc_title=document.title,
                    token_count=self.token_counter.count(content),
                )
            )
        return chunks
