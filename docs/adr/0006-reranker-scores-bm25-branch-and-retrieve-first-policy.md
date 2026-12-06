# ADR 0006: LLM reranker scores each candidate, BM25 is a fused branch only, and a "retrieve first" policy

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-021, US-024, US-025, NFR-008, NFR-023, AI-04, AI-10 |

The owner accepted these model changes after the spikes.

## Context

| Force | Detail |
|---|---|
| Problem | The LLM reranker must return a valid result from a small local model. |
| Problem | Exact-fact questions need a lexical branch, but a lexical branch alone ranks a hard distractor first. |
| Problem | A comparison of answer models must show answer quality, not tool-use skill. A small model may skip `retrieve_data` and invent cited facts. |
| Constraint | The three scores (RRF about 0.016, FlashRank 0 to 1, LLM 0 to 10) have different scales. |

## Decision

| Part | Decision |
|---|---|
| LLM reranker | The model returns a structured score from 0 to 10 for each candidate, not an order list. A score outside the candidate range and a duplicate are dropped. An unscored candidate keeps its earlier place after the scored ones. An error keeps the order of the step before. |
| BM25 | A `rank-bm25` branch over the chunk text, built in memory on first use, fused with the other branches. It never replaces them. |
| Retrieval policy | A retrieval recipe sets "model decides" or "retrieve first". With "retrieve first", the retrieved units go into the first model call, and the model can still call the tools within the budget. Chat uses the global setting, "model decides" by default. |

## Alternatives

| Option | Rejected because |
|---|---|
| An LLM order list | Gemma returned a full, valid order on only 3 of 20 calls. |
| BM25 as the only branch, or as a replacement for dense search | Exact-fact questions rank second behind the hard distractor. |
| Always "model decides" | A model comparison would measure tool use, not answers. |
| Always "retrieve first" | It removes agentic retrieval from chat. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | Score output is valid on small models, and one bad score does not break the ranking. |
| ✅ Benefit | BM25 adds exact-term recall to fusion. FlashRank and LLM scores raise MRR on the bundled dataset. |
| ✅ Benefit | With "retrieve first", every answer model gets the same sources, so a model comparison is fair. |
| ⚠️ Cost | LLM scores are slow: p95 10.3 s against 0.3 s with FlashRank. |
| ⚠️ Cost | A model that decides on its own can skip retrieval. A recipe must set the policy on purpose. |
| ⚠️ Cost | BM25 rebuilds after each ingestion and reloads from the three stores after a restart. |
| ⚠️ Cost | A relative cutoff is needed, because stage scores differ in scale. |

## Evidence

| Source | Result |
|---|---|
| Spike 2 (model-tasks) | The order list failed 17 of 20 calls. A score for each candidate passed 20 of 20, and the expected source scored highest on 19. |
| Spike 7 (bm25) | 50,000 chunks: 0.35 s build, 95 ms query. Exact-fact questions rank second behind the hard distractor. |
| Spike 6 (flashrank) | 40 candidates in 0.03 s (TinyBERT) or 0.9 s (MiniLM-L-12). MRR 0.778 to 0.881 over BM25. |
| Spike 1 (langgraph-tools) | `qwen3:1.7b` skipped the tool on 9 of 10 questions and invented cited facts. |
| Retrieval-only run (historical; no stored report) | Bundled dataset as it was then (47 questions; now 61): hybrid RRF MRR 0.897, with BM25 and FlashRank 0.929 (p95 0.31 s), with LLM scores 0.954 (p95 10.3 s). |
| Run with answers | Model decides: MRR 0.937, p95 4.7 s. Retrieve first: MRR 0.929, p95 6.3 s. |
| Experiment `experiment_cf91394904c0` | Model decides: MRR 0.926, 95.7% passed. Retrieve first: MRR 0.929, 93.6% passed. |
| Build | Reranker settings apply to the graph LLM reranker, and BM25 reloads from every detail store. |
