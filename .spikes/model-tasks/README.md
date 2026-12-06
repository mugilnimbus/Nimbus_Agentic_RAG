# Spike: the five model tasks with structured output

**Question:** Do rewrite, multi-query, HyDE, LLM rerank, and chunk notes (summary, keywords, questions) each return a valid Pydantic object from Gemma 4 E4B in LM Studio?

**Pass test:** 20 of 20 valid objects for each task, with retries counted.

**Time box:** 2 hours.

**Setup:** Linux, langchain-openai 1.8.0, `method="json_schema"`, temperature 0.3, one retry. Inputs vary: the bundled questions, and random 120-word chunks of the bundled dataset.

**Run:**

```bash
.spikes/dependencies/out/.venv/bin/python .spikes/model-tasks/run.py BASE_URL MODEL 20
.spikes/dependencies/out/.venv/bin/python .spikes/model-tasks/rerank_scores.py
```

## Result

| Task | Valid, first try | After retry | Failed | Median time |
|---|---|---|---|---|
| Rewrite | 20 | 0 | 0 | 2.8 s |
| Multi-query (exactly 3) | 20 | 0 | 0 | 5.5 s |
| HyDE passage | 20 | 0 | 0 | 3.4 s |
| Chunk notes | 20 | 0 | 0 | 6.9 s |
| LLM rerank, order list | 2 | 1 | 17 | 7.9 s |
| LLM rerank, score for each candidate | 20 | - | 0 | 5.4 s |

The order-list schema always parsed, but the content was wrong. Gemma usually returned one number, for example `[1]`, and sometimes `[0]`, outside the range 1 to 5. The schema cannot force a permutation.

The score schema asks for one `{candidate, score 0-10}` item for each candidate. It returned all 5 candidates on 20 of 20 calls. The candidate from the expected source scored highest on 19 of 20.

Status: **passed, with one design change.**

## Decision

1. The LLM reranker asks for a score for each candidate, not an order list.
2. The parser drops numbers outside the candidate range and duplicates. A candidate with no score keeps its old place after the scored candidates.
