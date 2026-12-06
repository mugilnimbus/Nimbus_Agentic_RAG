# Spike: BM25 with rank-bm25

**Question:** Can `rank-bm25` serve as an in-memory BM25 branch over the chunk text of a plane: fast to build, fast to query, and useful on the bundled dataset?

**Pass test:** builds over the bundled dataset in under 1 s, and returns the expected chunk first for the exact-fact questions.

**Time box:** 1 hour.

**Setup:** Linux, 24 CPU threads, rank-bm25 0.2.2, the spike environment from [dependencies](../dependencies/README.md). The text sources of the bundled dataset (19 of 21; the DOCX and PDF sources need the Nimbus extractor), split into 120-word chunks.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/bm25/run.py`

## Result: passed for speed; the exact-fact test failed by design of the dataset

| Measure | Result |
|---|---|
| Build, 21 chunks | 0.46 ms |
| Build and query, 10,000 chunks | 0.07 s and 11 ms |
| Build and query, 50,000 chunks | 0.35 s and 95 ms |
| 42 questions: hit at 1, MRR | 30 of 42, 0.791 |
| Exact-fact questions first | 0 of 2 text-source questions. Both rank second. The other 2 are in DOCX and PDF sources, outside this spike. |

The two Orchid questions rank second because the hard distractor "Orchid Relay v1 Retirement Notice" shares every query word. That distractor exists to defeat lexical-only search. The [FlashRank spike](../flashrank/README.md) shows that a reranker after BM25 fixes this kind of miss.

## Decision

Build BM25 as one more search branch on `rank-bm25`, fused with the other branches. Do not offer it as the only branch in a default. Rebuild the index after each ingestion; 50,000 chunks build in 0.35 s.
