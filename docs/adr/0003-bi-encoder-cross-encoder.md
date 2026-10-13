# ADR 0003: Bi-Encoder + Cross-Encoder Two-Stage Retrieval

## Status
Accepted

## Context
Dense embedding bi-encoders (`all-MiniLM-L6-v2`) embed queries and documents independently for fast sub-millisecond vector search, but miss complex token-level interactions. Cross-encoders perform joint full-attention over the query and document simultaneously, providing state-of-the-art relevance at high computational latency (~100-300ms).

## Decision
We implemented a **Two-Stage Multi-Stage Retrieval Architecture**:
1. **Stage 1 (Candidate Generation)**: Bi-encoder vector search + BM25 retrieve top-20 candidates each.
2. **Stage 2 (Fusion)**: RRF combines candidates into top-10.
3. **Stage 3 (Precision Reranking)**: Cross-encoder (`ms-marco-MiniLM-L-6-v2`) re-scores the top-10 candidates to produce the final top-5.

## Consequences
- **Positive**: Combines the sub-millisecond speed of bi-encoders with the precision of full-attention cross-encoders.
- **Positive**: Empirical benchmark demonstrated superior Context Recall (0.800) over single dense search (0.600).
- **Trade-off**: Adds cross-encoder inference latency to the query path.