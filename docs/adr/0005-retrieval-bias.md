# ADR 0005: Retrieval Bias in Hybrid Search

## Status

Accepted.

## Context

The pipeline uses two rankers (dense embeddings via ChromaDB, sparse BM25
via rank-bm25) merged with Reciprocal Rank Fusion. Each ranker introduces
systematic bias that affects which RFC sections appear in the final results.

## Known Biases

### Dense retrieval bias

- **Length bias.** Sentence-transformer embeddings compress longer passages
  into the same 384-dimensional space as short ones. Longer sections lose
  information density, reducing cosine similarity scores for detailed
  normative text (e.g., full ABNF grammars).

- **Recency bias in training data.** all-MiniLM-L6-v2 was trained on
  general web text. RFC-specific terminology (MUST, SHOULD, normative
  references, IANA considerations) is underrepresented. Sections using
  plain English outperform sections dense in protocol jargon.

- **Query-document asymmetry.** Queries are typically one sentence.
  Documents are 200-500 token chunks. The embedding model was not
  fine-tuned for this asymmetry, which degrades retrieval precision
  for specific technical questions.

### Sparse retrieval bias

- **Vocabulary bias.** BM25 rewards rare terms. Sections containing
  uncommon acronyms or protocol-specific identifiers (ECDHE, HPACK,
  QUIC) score higher than sections explaining the same concepts in
  general terms. This is a feature for exact-match queries but a bug
  for conceptual queries.

- **Section length bias.** BM25 normalizes by document length, but the
  normalization parameter (b=0.75 by default) may not be optimal for
  RFC chunks, which vary from 50 to 500 tokens.

### Fusion bias

- **RRF rank compression.** RRF maps all scores to the range (0, 1/k].
  A document ranked #1 by both rankers gets score 2/61 = 0.033. A
  document ranked #1 by one and #20 by the other gets 1/61 + 1/80 =
  0.029. The difference is small, which means RRF is robust to ranker
  disagreement but also insensitive to strong single-ranker signals.

- **Top-k truncation.** Both rankers return top-20 candidates before
  fusion. Relevant documents ranked 21+ by both rankers are invisible
  to the pipeline. This is a hard cutoff, not a soft decay.

## Decision

Ship with these biases documented and uncorrected. The rationale:

1. No RFC-specific retrieval benchmark exists to measure whether a
   correction actually improves results.
2. RRF already mitigates the worst cases by requiring agreement between
   two independent rankers.
3. The reranker slot (currently pass-through) is the correct place to
   address ranking quality once a real cross-encoder is wired in.

## Consequences

- Users querying for conceptual explanations may get keyword-heavy
  results rather than the most relevant normative sections.
- Short, jargon-dense sections (status codes, error definitions) will
  be overrepresented relative to longer explanatory sections.
- These biases are acceptable for the current corpus size (2 RFCs,
  412 chunks). They will need revisiting if the corpus grows to
  hundreds of RFCs.

## Future Work

- Evaluate with a manually curated RFC retrieval benchmark.
- Experiment with learned fusion (e.g., logistic regression on rank
  features) once evaluation data exists.
- Tune BM25 parameters (k1, b) on RFC-specific data.
- Wire in a cross-encoder reranker trained on technical documents.