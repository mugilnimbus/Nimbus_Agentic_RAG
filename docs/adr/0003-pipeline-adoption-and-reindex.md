# ADR 0003: Pipeline adoption by a browser POST, stale assets, and re-index

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-016, US-017, US-028, NFR-030, NFR-032, NFR-033 |

## Context

| Force | Detail |
|---|---|
| Problem | The owner finds the best recipe pair in the test bench. Chat, search, MCP, and uploads in the RAG app must then use that pair. |
| Problem | Assets indexed with an older ingestion recipe no longer match the adopted pipeline. A new embedding model makes old vectors unusable beside new ones. |
| Constraint | Neither service calls the other, and the app never reads the test bench database (ADR 0002). |
| Constraint | A pipeline carries key variable names, never keys. A public endpoint must use `https`. |

## Decision

Add a **Use in RAG app** button. The browser fetches the recipe pair and its connections from the test bench (`GET /api/testbench/export`) and sends them with `POST /api/pipeline` to the app. The app checks both recipes against the stage catalog and every connection against the safety rule, then keeps its own copy. Only three routes accept a cross-origin browser request, and only from the test bench origin: `POST /api/pipeline`, and the test bench reads `GET /api/feedback` and `GET /api/assets/{id}/original` (`src/api/server.py`, `CROSS_ORIGIN_PATHS`).

When the adopted ingestion recipe differs from the one that indexed an asset, the app marks that asset stale. The owner presses **Re-index assets**, and the app queues each stale asset again from its stored original. Chat answers from the old index until each asset is re-indexed. A different embedding model clears the app vector collections at the start of the re-index, and new uploads keep the old embedding model until then. One index never mixes two embedding models.

## Alternatives

| Option | Rejected because |
|---|---|
| The app calls the test bench, or reads its database | Excluded by ADR 0002: neither service calls the other or reads the other's data. |
| Other adoption designs | No other option is recorded. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | The two services stay independent. The adopted pipeline survives an app restart. |
| ✅ Benefit | A refused pipeline (HTTP 400) leaves the earlier pipeline in force. |
| ✅ Benefit | A re-index starts only when the owner asks, so no hidden load starts after an adoption. |
| ✅ Benefit | One index holds one embedding model, so a vector search never compares two spaces. |
| ⚠️ Cost | The normal path needs the owner's browser, because the browser carries the recipes across. |
| ⚠️ Cost | Until the re-index ends, an index holds assets from two ingestion recipes. |
| ⚠️ Cost | Agentic chunking runs on the `default` connection only, so a pipeline with agentic chunking on another connection is refused. |
| ⚠️ Cost | An asset with no stored original, a full queue, or an asset already queued is skipped and listed in the reply. |

## Evidence

| Source | Result |
|---|---|
| Build | Use a test bench pipeline in the RAG app with re-indexing (`src/application/adopted.py`). |
| Build | Skip queued assets on re-index, keep the registry on a failed delete, and guard the reset. |
| Tests | `tests/test_adopted_pipeline.py` |
| Live run | In headless Brave: **Use in RAG app**, **Re-index assets** (4 assets), chat, and every page, with no console error and no failed request. The adopted pipeline survived an app restart. MCP `retrieve_data` returned the fact. |
