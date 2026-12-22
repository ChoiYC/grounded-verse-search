# Results

Run: 2026-12-22 14:28 · situations: 87 · topics: 29 · searchable verses: 451 · chat model: gemma4:e4b (temperature 0, seed 7) · embedding model: embeddinggemma-local · new model calls: 0, cached: 264 · 0.0 min · Windows AMD64

## 1. Retrieval: situation -> top 5 verses

Relevant = the verse (or an overlapping range) is listed under the situation's topic in the dataset's `topic_verses`.

| Method | Hit@5 | Precision@5 | MRR@5 |
|---|---|---|---|
| Baseline: keyword (BM25) | 43.7% | 12.6% | 0.266 |
| Embeddings only (EmbeddingGemma) | 79.3% | 40.7% | 0.592 |
| Hybrid: BM25 + embeddings (RRF) | 56.3% | 23.0% | 0.426 |
| Hybrid + rerank by gemma4:e4b | 69.0% | 32.6% | 0.559 |

## 2. Made-up quotes: free-form vs constrained

Every citation is checked by the deterministic verifier against the World English Bible.

| | Free-form (model quotes from memory) | Constrained (model picks numbers, code inserts text) |
|---|---|---|
| Answers | 87 | 87 |
| Verse citations | 277 | 261 |
| Exact WEB text (or reference only, verse exists) | 44 | 261 |
| Wording close to the verse, not the text (other translation / paraphrase) | 207 | 0 |
| Wording not in the cited verse | 26 | 0 |
| Verse does not exist | 0 | 0 |
| **Citations blocked by the verifier** | **233 (84.1%)** | **0 (0.0%)** |
| Answers with at least one blocked citation | 85 (97.7%) | 0 (0.0%) |

Constrained pipeline, check-and-retry loop:

- Answers that needed a retry: 3 of 87 (total retries 3).
- Problems found in first replies (bad number, duplicate, quote or extra reference in the explanation): 3.
- Answers still failing after 2 retries (bad explanation dropped, verse kept): 0.
- Picked verses that are in the situation's topic list: 79 of 261 (30.3%).
