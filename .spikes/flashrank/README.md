# Spike: FlashRank local cross-encoder

**Question:** Can FlashRank rerank 40 candidates on this CPU fast enough to be a reranker stage?

**Pass test:** reranks 40 candidates in under 2 s; record the download size and the effect on MRR.

**Time box:** 1 hour.

**Setup:** Linux, 24 CPU threads, flashrank 0.2.10 (ONNX runtime), rank-bm25 0.2.2. Candidates: the BM25 top 40 over 60-word chunks of the bundled text sources (33 chunks, so the pool is 33). 42 questions.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/flashrank/run.py`

## Result: passed on Linux

| Model | Load | Rerank, median and max | MRR, BM25 then reranked | Hit at 1 |
|---|---|---|---|---|
| ms-marco-TinyBERT-L-2-v2 (3 MB) | 0.9 s | 0.028 s, 0.034 s | 0.778 → 0.881 | 29 → 36 |
| ms-marco-MiniLM-L-12-v2 (22 MB) | 1.7 s | 0.90 s, 0.97 s | 0.778 → 0.869 | 29 → 35 |

The models download on first use (39 MB on disk for both) from Hugging Face. On this small dataset the tiny model is as good as the large one and 30 times faster.

Not run: Windows. The ONNX runtime has Windows wheels (see the dependency spike), but the speed on Windows is not measured.

## Decision

Build FlashRank as a reranker option. Default model: `ms-marco-TinyBERT-L-2-v2`; offer `ms-marco-MiniLM-L-12-v2` as a choice. Keep the model cache in the ignored data folder, and say in the security notes that the first use downloads it.
