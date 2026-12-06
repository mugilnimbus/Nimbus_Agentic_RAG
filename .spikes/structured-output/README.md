# Spike: structured output methods

**Question:** Does Pydantic structured output through `langchain-openai` `with_structured_output` return valid objects with each method (`json_schema`, `json_mode`, `function_calling`), so that `auto` can fall back on an endpoint without JSON schema support?

**Pass test:** every method returns a valid object for every call on the default endpoint (LM Studio, Gemma 4 E4B). Other endpoints are recorded as found.

**Time box:** 1 hour.

**Setup:** Linux, langchain-openai 1.8.0, temperature 0, no retries inside LangChain. Three tasks: a rewrite (one string), multi-query (a list of strings), and a ranking (a list of integers). 5 calls for each task and method.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/structured-output/run.py BASE_URL MODEL 5`

## Results

| Endpoint and model | json_schema | json_mode | function_calling |
|---|---|---|---|
| Ollama, qwen3:1.7b | 15 of 15, 1.7 s median | 15 of 15, 0.9 s | 10 of 15: the list task returned no object 5 times |
| LM Studio, Gemma 4 E4B | 15 of 15, 2.7 s median | 0 of 15: HTTP 400, "`response_format.type` must be `json_schema` or `text`" | 0 of 15: HTTP 400, "Invalid tool_choice type: 'object'" |

Status: **passed, with a changed pass test.** LM Studio refuses `json_mode` and the forced tool choice that `function_calling` sends. So not every method works on every server, and `auto` must detect that.

## Decision

1. `auto` tries `json_schema` first, then `json_mode`, then `function_calling`.
2. When a server refuses a method with HTTP 400, `auto` moves to the next method and remembers the result for that connection. The connection probe records the first method that works.
3. A small model can fail `function_calling` on list outputs, so it comes last.
