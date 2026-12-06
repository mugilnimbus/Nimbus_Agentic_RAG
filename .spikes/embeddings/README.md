# Spike: OpenAIEmbeddings against LM Studio

**Question:** Does `langchain-openai` `OpenAIEmbeddings` return the same vectors as the raw `openai` client that Nimbus uses today?

**Pass test:** cosine 0.999 or more for every text, with `check_embedding_ctx_length=False`.

**Time box:** 1 hour.

**Setup:** Linux, LM Studio, 23 texts: the bundled text chunks, one question, and one text with accents, Chinese, and an emoji.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/embeddings/run.py BASE_URL MODEL [MODEL ...]`

## Result

| Model | Dimensions | Lowest cosine | First call (load) | 23 texts, raw | 23 texts, LangChain |
|---|---|---|---|---|---|
| EmbeddingGemma 2 | 768 | 1.000000 | 1.7 s | 0.31 s | 0.30 s |
| nomic-embed-text v1.5 | 768 | 1.000000 | 0.67 s | 0.23 s | 0.17 s |

`embed_query` also matched the raw vector exactly.

Status: **passed.** Without `check_embedding_ctx_length=False`, LangChain sends token IDs, which LM Studio does not accept. Always set it.
