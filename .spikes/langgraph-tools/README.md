# Spike: LangGraph tool calling over chat completions

**Question:** Does a LangGraph agent with `langchain-openai` `bind_tools` call `retrieve_data` with valid arguments, answer with citations, and stream tokens and tool events, on the default model (Gemma 4 E4B in LM Studio)?

**Pass test:** for 10 representative questions, a valid `retrieve_data` call, a cited answer, and streamed tokens on every question.

**Time box:** 2 hours.

**Setup:** Linux, langgraph 1.2.22, langchain-openai 1.8.0. A two-node graph (agent, tools) with `ToolNode` and `tools_condition`, a recursion limit of 8, and `stream_mode=["messages", "updates"]`. `retrieve_data` runs real BM25 over the bundled dataset. The first 10 text-source questions.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/langgraph-tools/run.py BASE_URL MODEL 10`

## Results

| Endpoint and model | Valid tool call | Streamed | Cited | All required terms | Errors |
|---|---|---|---|---|---|
| Ollama, qwen3:1.7b | 0 of 10 | 10 of 10 | 9 of 10 | 0 of 10 | 0 |
| LM Studio, Gemma 4 E4B | 10 of 10 | 10 of 10 | 10 of 10 | 9 of 10 | 0 |

The graph, the tool node, and streaming work. The small qwen3 model answered without the tool on 9 of 10 questions and invented facts with citations (for example "port 8080"). On the tenth it called the tool 3 times with a malformed argument: `query` was an object, not a string.

Gemma called `retrieve_data` with valid arguments on every question (1 or 2 calls each), cited every answer, and streamed tokens. 1.5 to 2.9 s for each question. The 10 questions took 25 s.

Status: **passed** on Gemma 4 E4B. A small model can skip the tool, so the design input below still applies.

## Design input

A test bench that compares models must not depend on each model choosing to call the tool. Proposed: a retrieval policy on the answering agent, "model decides" or "retrieve first". "Retrieve first" runs the retrieval graph before the first model call, so every model answers from the same sources. Tool arguments keep the existing validation.
