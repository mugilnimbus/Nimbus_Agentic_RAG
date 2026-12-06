# Spike: switching models per stage

**Question:** Can one run use two chat models and two embedding models, with LM Studio loading each on demand?

**Pass test:** every call answers. Record the load time and memory of each swap.

**Time box:** 1 hour.

**Setup:** Linux, 2 x RTX 3080 Ti (12 GB each), 30 GB RAM. LM Studio just-in-time loading, default settings. All models unloaded first.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/model-switching/run.py BASE_URL gemma-4-e4b-it gemma-4-12b-it-qat text-embedding-embeddinggemma-2 text-embedding-nomic-embed-text-v1.5`

## Result

| Step | Model | Time | Answer |
|---|---|---|---|
| 1 | Gemma 4 E4B (6.3 GB) | 5.5 s | Blue |
| 2 | EmbeddingGemma 2 | 1.3 s | 768 dims |
| 3 | Gemma 4 12B QAT (7.2 GB) | 9.6 s | Blue |
| 4 | nomic-embed-text v1.5 | 0.8 s | 768 dims |
| 5 | Gemma 4 E4B again | 3.6 s | Blue |
| 6 | Gemma 4 12B QAT again | 4.3 s | Blue |

After the run only the last model stayed loaded, with 5.2 GB used on each GPU. With its default settings, LM Studio keeps one just-in-time model and unloads the previous one. So steps 5 and 6 loaded again. A warm call takes about 1 s.

Status: **passed.** Every swap worked without an error.

## Decision

1. The experiment runner groups the calls of one stage and one model together. For example, it enriches every chunk with one model before it embeds with another.
2. The runner records the load time of the first call to each model, so a slow swap does not count as slow retrieval.
3. To keep several models loaded, the owner can load them in LM Studio first (`lms load`). Nimbus does not manage LM Studio.
