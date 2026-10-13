# ADR 0001: 5-Phase Structural Chunking vs. Naive Splitting

## Status
Accepted

## Context
Standard RAG implementations use fixed-character or recursive token splitters (`RecursiveCharacterTextSplitter`). When applied to structured protocol specifications (RFCs), naive splitters split mid-sentence, truncate ABNF grammar blocks, and divorce paragraphs from their section headings. This destroys dense embedding precision and retrieval quality.

## Decision
We implemented a custom **5-Phase Structural Chunker** (`src/ingestion/chunker.py`):
1. **Section Header Parsing**: Hierarchical regex detection of RFC section notation (`1.`, `1.1.`, `1.1.1.`).
2. **Block Classification**: Classifies chunks as `PROSE`, `CODE`, `BOILERPLATE`, or `REFERENCE`.
3. **Hierarchical Merging**: Bottom-up merging of tiny child sections into parent sections to preserve context.
4. **Paragraph Overflow Splitting**: Splits oversized sections strictly on double-newline paragraph boundaries while prepending the section header to every sub-chunk.
5. **Deterministic Metadata Enrichment**: Assigns SHA-256 deterministic IDs based on `doc_id + section_number + index`.

## Consequences
- **Positive**: Eliminates orphaned context; code blocks remain intact; chunks carry explicit RFC provenance.
- **Trade-off**: Requires RFC-specific structural heuristics; not universally applicable to unstructured prose.