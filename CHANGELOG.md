# Changelog

Every notable change, one section for each version. The format follows Keep a Changelog, and versions follow Semantic Versioning.

## Unreleased

### Added

- A separate RAG test bench service: model connections, ingestion and retrieval recipes, datasets with drafted questions, experiments, a pipeline diagram with stage times, and three resets.
- Pipeline adoption: the test bench sends a recipe pair to the RAG app, and Re-index assets rebuilds old assets.
- Shared LangGraph graphs for ingestion, retrieval, and the answering agent.
- A BM25 branch, a FlashRank cross-encoder reranker, and LLM scores for each candidate.
- Three long sources and 14 questions in the bundled dataset (24 sources, 61 questions).
- Settings → Appearance in both web apps: system, light, or dark theme, and seven palettes.
- `version` in `GET /api/health`, and a stable `code` in every error body, on both services.
- `LOG_RETENTION_DAYS` (default 30): each service deletes older logs, model-call records, timings, and executions at start-up.
- `scripts/check_accessibility.py`: a WCAG 2.1 AA spot check of both web apps in a headless browser.
- The correction rate (thumbs-down share of the last 50 ratings) on Dashboard, Performance and in `GET /api/performance`.
- `scripts/measure_performance.py`: chat, retrieval, ingestion, page load, and memory numbers from the running app.
- The MIT License.

### Changed

- "Retrieve first" gives the model its sources as a tool result instead of a user message: the injection set's attack success went from 1 of 8 to 0 of 8.
- Dashboard, Performance shows input and output token counts again; it read old field names and showed 0.
- A long session list no longer pushes the chat area and the message box below the window.
- No text in either web app is smaller than 12 px. Some labels were 8 to 11 px.
- The chat message box has an accessible name, the active Prompts editor tab is readable, and the closed command palette no longer takes keyboard focus.
- Python 3.12 is the minimum supported version (was 3.11).
- Both services accept a request body up to 200 MiB, from one `MAX_REQUEST_BYTES` setting (was 220 MiB in code).
- The chat model can ingest a file only when the user's message names its exact path.
- Neo4j connections time out after 10 s, and a pooled connection after 30 s.
- Chat runs on chat completions with bound tools instead of the Responses API.
- Chat, Dashboard, and Test bench use the current UI kit frame: status chips, a section list, details in drawers, and hints on hover. Destructive actions ask in a confirm dialog, and every view has loading, empty, and error states with Retry.
- The theme follows the system setting by default (was black).
- Faster storage calls: the runtime SQLite store keeps one idle connection and syncs normally, PostgreSQL connections are reused, embeddings reuse one client, and a query embedded twice at once is sent once. Retrieval p50 228 ms to 37 ms, ingestion of the bundled dataset 16.9 s to 4.1 s, `/api/health` 67 ms to 12 ms; retrieval quality unchanged.

### Removed

- `theme.css` and `styles.css`. All project styles are in one `app.css` on the kit tokens.
- The old evaluation page, routes, and scripts. Experiments replace them.

### Fixed

- The test bench dataset list shows when question drafting finishes, without a reload.
- A message that fails to send comes back to the chat box instead of leaving it locked.
- The closed command palette no longer takes keyboard focus (UI kit fix).
- Re-index skips an asset when the queue is full, instead of failing the request.
- A failed object delete keeps the registry row, so the integrity check still sees the asset.
- An app reset waits until no ingestion job runs.
- A failed search goes back to the model as text, so the chat turn still answers.
- The reranker temperature and token settings apply, and BM25 reloads from every detail store after a restart.
