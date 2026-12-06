# ADR 0004: Chat on chat completions with bound tools

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-006, US-011, US-012, US-020, AI-04, AI-08 |

The owner first chose a LangGraph agent, then accepted this design after spike 1.

## Context

| Force | Detail |
|---|---|
| Problem | The chat agent must call `retrieve_data` and `ingest_data`, stream tokens and tool events, and cite sources. |
| Problem | The first agent used the OpenAI Responses API. The owner wants any OpenAI-compatible server, including local ones. |
| Constraint | Not every OpenAI-compatible server has the Responses API. |
| Constraint | The test bench must run the same agent and score its answers. |

## Decision

Build the agent as a LangGraph agent graph over chat completions (`src/pipelines/agent.py`), with the two tools bound by `langchain-openai` `bind_tools`. The tool definitions come from the same MCP contracts. The agent loads and saves a local conversation state for each session. A queued ingestion ends the turn.

## Alternatives

| Option | Rejected because |
|---|---|
| The Responses API | Not every OpenAI-compatible server has it. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | The agent runs on any OpenAI-compatible chat endpoint, such as LM Studio, Ollama, vLLM, OpenAI, and OpenRouter. |
| ✅ Benefit | One agent serves chat and the test bench. A mode sets the tool-call budget: fast 1, balanced 2, deep 2 to 12. |
| ✅ Benefit | A final message with no text gets one retry without tools in the RAG app. |
| ⚠️ Cost | Tool calling quality depends on the model. A small model can skip the tool (see ADR 0006). |
| ⚠️ Cost | An endpoint error on a turn is not caught inside the graph. The turn fails and shows the error. |
| ⚠️ Cost | A queued ingestion ends the turn with no second model call, because LM Studio cancelled an embedding model load when two calls collided. |

## Evidence

| Source | Result |
|---|---|
| Spike 1 (langgraph-tools) | Gemma 4 E4B in LM Studio made a valid `retrieve_data` call on 10 of 10 questions, streamed, and cited every answer. `qwen3:1.7b` skipped the tool on 9 of 10. |
| Build | The RAG app runs on the LangGraph graphs and the Responses agent is removed. |
| Live run | `POST /api/ask` in balanced mode: the model called `retrieve_data`, and the answer cited the source. Experiment `experiment_cf91394904c0`: 100% of answers cited. |
