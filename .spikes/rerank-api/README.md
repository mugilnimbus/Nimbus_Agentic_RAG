# Spike 13: rerank API against a real cross-encoder

**Question.** Does `ApiReranker` work with a real cross-encoder behind a Cohere-style `POST /rerank`?

**Setup (Linux).** `run.py` starts a local server that speaks the format of llama.cpp `--reranking`, Infinity, and Jina. The server wraps the FlashRank `ms-marco-TinyBERT-L-2-v2` cross-encoder, which was already cached in `var/flashrank`. The candidates are the 18 Markdown and text sources of the bundled dataset. The queries are the first 10 dataset questions.

**Result: passed.**

| Check | Result |
|---|---|
| API order equals the direct cross-encoder order | 10 of 10 |
| Latency for 18 candidates | p50 36 ms, max 60 ms |
| Request | `POST /rerank` with `model`, `query`, `documents`, `top_n`, and the bearer key |
| Wrong key | `RuntimeError`: HTTP 401 with the server message |
| Server down | `ConnectError`; the retrieval graph keeps the earlier order and records the error |

**Limit.** The server is a local stand-in. A llama.cpp, Infinity, or hosted Jina server was not run. The request and reply format are the same.
