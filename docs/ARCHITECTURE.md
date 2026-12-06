# Nimbus architecture

Open the [architecture viewer](architecture/index.html) to inspect the system, its data, and its main journeys. Run `node docs/architecture/check.mjs` to validate the model.

Nimbus is two services in one repository: the RAG app and the RAG test bench. The two services share the data containers. Each service has its own namespaces in them. Neither service calls the other.

| Service | Entry point | Address | Responsibility |
|---|---|---|---|
| RAG app | `main.py`, `api.server` | `HOST` and `PORT`; MCP on `MCP_PORT` | Chat at `/`, dashboard at `/dashboard`, ingestion, retrieval, and the two local tools. |
| Test bench | `bench.py`, `bench_api.server` | `BENCH_HOST` and `BENCH_PORT` (default 8102) | Web app at `/`. Connections, recipes, datasets, and experiments. |

Start, stop, and restart each service with `nimbusctl.py`. Stopping one service never stops the other.

## Shared containers and namespaces

| Resource | RAG app | Test bench |
|---|---|---|
| PostgreSQL | Main database | `nimbus_eval` database |
| Qdrant | Main collections | `nimbus_eval_metadata` and `nimbus_eval_details` collections |
| Neo4j | Main labels | `Eval` label prefix |
| MinIO | Main bucket | `nimbus-eval-files` bucket |
| SQLite | `data/runtime.sqlite` | `data/evaluation-runtime.sqlite`, and `data/testbench.sqlite` for connections, recipes, datasets, and experiments |

The test bench namespace names can change with the `EVAL_*` variables in `.env`. A reset in one service never touches the data of the other.

| Part | Responsibility |
|---|---|
| Browser | Accept documents and questions. Show streamed answers, sources, and jobs. Show experiment results in the test bench web app. |
| RAG app | Serve the chat and the dashboard. Coordinate ingestion, retrieval, and the two local tools. |
| Test bench | Run experiments over recipes and datasets. Report scores and timings. |
| Model server | Produce chat completions with tool calls, and embeddings. Provide vision output for supported document images. Run optional query transforms and LLM reranking. |
| Rerank API (optional) | Score query and chunk pairs with a cross-encoder through a Cohere-style `/rerank` endpoint. |
| MinIO | Keep original bytes and canonical manifests. Serve original downloads. |
| Qdrant, Neo4j, PostgreSQL | Store metadata for discovery. Store detailed chunks in the selected databases. PostgreSQL also keeps a copy of each manifest. |
| SQLite | Keep settings, sessions, jobs, and traces for the app. Keep the same kinds of records for the test bench. |

## Ingest an asset

Nimbus queues the asset, preserves its original bytes, extracts the content, and applies the selected chunking strategy. It writes metadata to Qdrant, Neo4j, and PostgreSQL. It writes detailed chunks to the selected databases, where each store also indexes the full chunk text: Qdrant as a dense vector, PostgreSQL as a full-text index, and Neo4j as a Lucene full-text index. It publishes the manifest after the required writes succeed.

When an asset is ingested again, Nimbus removes the chunks that the new version no longer has, and the detail records in stores that are no longer selected. Chunk IDs depend on position, not on the chunking strategy, so without this step a comparison would mix chunks from two strategies.

## Answer a question

Nimbus sends the question and the two tool definitions to the model. When the model calls `retrieve_data`, one retrieval plan runs. The plan comes from the saved settings and the agent mode:

1. **Transform.** Optionally rewrite the query, write query variants, or write a hypothetical answer (HyDE).
2. **Search.** Run the selected branches in parallel: metadata search in each selected database, content search in each selected detail store, or both.
3. **Fuse.** Merge the branch lists with reciprocal rank fusion, min-max weighted fusion, or the original formula.
4. **Expand the graph.** Optionally add units linked to the top candidates.
5. **Rerank.** Optionally reorder with an LLM, with MMR diversity, or with a rerank API.
6. **Fetch and widen.** Read details through store references, then optionally add neighbor or parent chunks.

Nimbus sends the tool result to the model and returns the answer with citations. A chat session also saves the provider response ID for the next turn.

## Check asset integrity

After each start, the RAG app reads every asset registry row in its own namespaces. It asks MinIO whether each manifest and original exists, without reading them. It reports an interrupted ingestion, a missing manifest, or a missing original in the health result and the asset list. The check itself never deletes or changes data. The repair that follows may change data. When a manifest is missing from MinIO, the app first restores it from the PostgreSQL copy. Only when there is no copy does it ingest the asset again from its original.

## Compare setups with experiments

The test bench replaces the old evaluation feature. It uses the same ingestion and retrieval code as the app, in its own namespaces. An experiment runs every ingestion recipe, then every retrieval recipe, over one dataset. It records case results, scores, and timings. Chunk-level metrics (hit rate, MRR, nDCG, and context precision) score each ranking. The report ranks each pair of recipes by MRR. Run an experiment in the test bench web app, or with `scripts/run_experiment.py`.

See the [API](API.md) for request fields and the [security notes](SECURITY.md) for local access and data handling.

## Test bench parts

The [architecture model](architecture/index.html) shows the test bench in detail. The code is in `src/bench_api`, `src/connections`, `src/recipes`, and `src/testbench`.

| Part | What it does |
|---|---|
| Model connections | Named OpenAI-compatible endpoints. A connection keeps the name of its key variable in `.env`, never the key. A probe finds the first structured output method that the server accepts, and a refused method falls back once at run time. |
| Recipes | One stage catalog in code checks every recipe and builds the dashboard forms. A saved recipe holds every stage. |
| Ingestion graph | A LangGraph state graph: resolve the recipe, extract, clean, chunk (11 Nimbus strategies and 2 LangChain splitters), enrich with models (optional), compose the embedded text, and index with the recipe embedding model. Each node calls the Nimbus ingestion phases. |
| Retrieval graph | Transform, search (with a BM25 branch on `rank-bm25`), weighted fusion, graph expansion, a chain of up to 3 rerankers (LLM scores, MMR, rerank API, FlashRank), a relative score cutoff, and context expansion. |
| Answering agent | A LangGraph agent over chat completions with one bound tool. The retrieval policy is "model decides" or "retrieve first", and a budget for each mode limits the tool calls. |
| Datasets | The bundled dataset, owner datasets in the same format, and model-drafted questions. A draft whose required terms are not in its source is dropped; the rest wait for the owner. |
| Experiments | For each ingestion recipe, clear the indexes and ingest; for each retrieval recipe, ask and score. The report ranks every pair by MRR, with the p95 latency and the spread over repeats. Three resets: Clear DBs, Clear runs, and Clear all. A reset is refused while an experiment runs. |

Every model stage names a connection and a model id. Recipes exist only in the test bench. The shared LangGraph graphs are in `src/pipelines`. Press **Use in RAG app** to send a recipe pair from the browser to the app, which runs it for chat, search, MCP, and uploads. Without an adopted pipeline, the app builds both recipes from its own settings and runs the same graphs.

## Test strategy

Release check: the retrieval regression gate (`uv run python scripts/run_experiment.py --gate`) runs before each release. It fails when MRR or hit rate falls more than the margin below the stored baseline in `bench/retrieval-gate.json`.
