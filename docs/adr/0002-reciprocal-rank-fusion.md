# ADR 0002: Reciprocal Rank Fusion (RRF) vs. Linear Score Interpolation

## Status
Accepted

## Context
Hybrid search requires combining dense vector search results (cosine distance in $[0, 2]$) with sparse keyword search results (BM25 scores in $[0, \infty)$). Linear score combination ($\alpha \cdot S_{dense} + (1-\alpha) \cdot S_{sparse}$) requires min-max normalization, which is unstable when score distributions shift between queries.

## Decision
We implemented **Reciprocal Rank Fusion (RRF)** (Cormack et al., 2009) with smoothing constant $k=60$:
$$RRFscore(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$

## Consequences
- **Positive**: Immune to score scale disparities; no calibration or normalization needed; highly stable out-of-domain.
- **Positive**: Mathematically guarantees that a document ranked #1 across multiple systems dominates documents ranked #1 in only one system.
- **Trade-off**: Discards the absolute magnitude of similarity scores, operating purely on ordinal ranks.