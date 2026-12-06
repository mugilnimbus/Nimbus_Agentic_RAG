# ADR 0005: Named model connections to any OpenAI-compatible endpoint, with structured output `auto`

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-020, US-021, AI-04, AI-05, NFR-021, NFR-032, NFR-033 |

The owner chose named connections over one endpoint, then accepted spike 11.

## Context

| Force | Detail |
|---|---|
| Problem | Each model stage (embedding, enrichment, transform, rerank, answer, judge, drafts) should use a different model, maybe on a different server. |
| Problem | Servers differ in how they return structured output. LM Studio accepts `json_schema` only. Ollama accepts three methods. |
| Constraint | Secrets stay in the ignored `.env`. |
| Constraint | Every model stage needs a validated structured object (AI-04). |

## Decision

A connection holds a name, a base URL, the name of its key variable, and a structured output setting: `auto`, `json_schema`, `json_mode`, or `function_calling`. The connection `default` comes from `OPENAI_BASE_URL`. Each model stage names a connection and a model id. A probe reads the model list, then sends one small structured request.

With `auto`, the call tries JSON schema, then JSON mode, then a tool call. On HTTP 400, it moves to the next method once and remembers the method for that connection. Any other endpoint error ends the call at once.

## Alternatives

| Option | Rejected because |
|---|---|
| One endpoint for every stage | It cannot compare a local model with a hosted one. |
| Keys saved in SQLite | Secrets would leave `.env`. |
| A fixed structured output method | LM Studio refuses `json_mode` and a forced tool call with HTTP 400. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | A recipe can compare models across servers in one experiment. |
| ✅ Benefit | A key never enters the database, a recipe, or an adopted pipeline. |
| ✅ Benefit | A server that refuses a method still works, after one fallback. |
| ⚠️ Cost | The owner adds each key to `.env` by hand and restarts the service. |
| ⚠️ Cost | A public endpoint must use `https`. `http` is allowed only to a loopback, private, or link-local address. |
| ⚠️ Cost | A hosted endpoint receives the questions, chunk text, and documents of every stage that uses it. |
| ⚠️ Cost | LM Studio keeps one just-in-time model loaded, so the experiment runner groups calls by stage and model to avoid reloads. |
| ⚠️ Cost | The app and the test bench use different model-call code (OQ-013 in the requirements). |

## Evidence

| Source | Result |
|---|---|
| Spike 11 (structured-output) | LM Studio accepted `json_schema` on 15 of 15 calls and refused the other two methods with HTTP 400. Ollama accepted all three. |
| Spike 4 (model-switching) | Every model swap works. LM Studio keeps one just-in-time model, so the runner groups calls by model. |
| Build | Named model connections with structured output and method fallback. 13 contract tests (`tests/test_connections.py`). Real run on LM Studio and Ollama: both saved `json_schema`. |
| Tests | `tests/test_connections.py` |
