# ADR 0001: LangGraph state graphs for orchestration, Nimbus code for storage

| Field | Value |
|---|---|
| Status | Accepted |
| Version | v0.1.0 |
| Requirements | US-006, US-021, US-024, NFR-023, NFR-026, AI-04 |

The owner decided this first for the test bench. The RAG app later moved onto the same graphs.

## Context

| Force | Detail |
|---|---|
| Problem | A recipe sets every ingestion, retrieval, and answer stage. The owner must compare any combination of stages. The code needs one place where each stage can be on, off, or swapped. |
| Problem | Nimbus keeps one canonical manifest in MinIO and the same chunk in three stores (Qdrant, Neo4j, PostgreSQL), joined by exact references. |
| Constraint | Both services must run the same ingestion, retrieval, and answer code, so a test bench result predicts the RAG app. |
| Constraint | Models are OpenAI-compatible endpoints. Model output must be a validated structured object (AI-04). |

## Decision

Build the ingestion graph, the retrieval graph, the answering agent, and the experiment runner as LangGraph state graphs in `src/pipelines`. Keep the storage layer as Nimbus code. Call models through `langchain-openai` with Pydantic structured output.

## Alternatives

| Option | Rejected because |
|---|---|
| LangChain vector store integrations for storage | They cannot keep the canonical manifest and the cross-store references. |
| Other orchestration options | No other option is recorded. |

## Consequences

| Effect | Detail |
|---|---|
| ✅ Benefit | A recipe maps directly onto graph nodes. A stage set to "none" or "off" is skipped by a conditional edge. |
| ✅ Benefit | One graph code serves both services. The app builds its recipes from its settings when no pipeline is adopted. |
| ✅ Benefit | Each node has a time, which feeds the `stage_ms` report and the pipeline diagram. |
| ⚠️ Cost | The project depends on `langgraph`, `langchain-openai`, `langchain-text-splitters`, `flashrank`, and `rank-bm25`. `langchain-community` was dropped because it is sunset. |
| ⚠️ Cost | Python 3.12 or later is required (`pyproject.toml`, NFR-044). |
| ⚠️ Cost | LangChain installs `langsmith`. Nimbus forces tracing off in `load_env_file` so no trace leaves the machine. |
| ⚠️ Cost | The old Responses agent loop was removed, not kept as a second path. |

## Evidence

| Source | Result |
|---|---|
| Spike 10 (dependencies) | `uv lock` resolves, every package has a Windows wheel, a LangGraph probe runs, and `mypy` passes for win32. It needed Python 3.11 or later; the project minimum is now 3.12 (OQ-024). |
| Spike 2 (model tasks) | Rewrite, multi-query, HyDE, and chunk summary returned a valid object on 20 of 20 calls through structured output. |
| Build | Test bench graphs, datasets, drafts, experiments, and resets on LangGraph. |
| Build | The RAG app runs on the LangGraph graphs. The Responses agent is removed. |
| Live run | Real Docker stack and LM Studio: experiment `experiment_cf91394904c0` ran and the app answered with citations. |
