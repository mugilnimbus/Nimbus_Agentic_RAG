<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/nimbus-logo-dark.png">
    <img src="docs/images/nimbus-logo-light.png" alt="Nimbus logo" width="220">
  </picture>
</p>

# Nimbus Agentic RAG

Want to compare document chunking and retrieval settings on the same questions?

Nimbus is a local retrieval-augmented generation (RAG) app plus a separate RAG test bench. The two products are two services in one repository. They share the data containers, and each uses its own namespaces. Neither service calls the other.

| Service | What it does | Address |
|---|---|---|
| RAG app | Answers questions with citations. Chat at `/`, dashboard at `/dashboard`, local MCP tools. | `http://127.0.0.1:8000` |
| RAG test bench | Compares ingestion and retrieval recipes on the same questions. Web app at `/`. | `http://127.0.0.1:8102` |

Every RAG stage is a separate setting, so one choice can change at a time:

| Stage | Choices |
|---|---|
| Chunking | 11 strategies, with optional contextual chunk headers |
| Detail stores | Any non-empty set of Vector (Qdrant), Graph (Neo4j), and SQL (PostgreSQL) |
| Query transform | None, rewrite, multi-query, HyDE |
| Search | Metadata, full chunk content, or both (hybrid): dense vectors, PostgreSQL full-text, and Neo4j Lucene BM25, plus an optional in-memory BM25 branch |
| Fusion | Reciprocal rank fusion, min-max weighted, legacy |
| Reranking | None, or a chain of up to 3: LLM scores, MMR diversity, FlashRank local cross-encoder, rerank API |
| Context | None, neighbor chunks, parent chunk |
| Experiments (test bench) | Hit rate, MRR, nDCG, context precision, document recall, faithfulness, relevance, and latency |

An OpenAI-compatible model uses two local tools to retrieve evidence or queue ingestion.

Run `uv run python scripts/setup.py` to install the locked dependencies. Follow the [quick start](#quick-start) to start the data services, the app, and the test bench.

[Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Security](docs/SECURITY.md)

<p align="center">
  <img src="docs/images/screen-chat.png" alt="RAG app chat: a cited answer with its six sources listed, dark theme" width="760">
</p>
<p align="center">
  <img src="docs/images/screen-test-bench.png" alt="Test bench: an experiment that compares two chunking recipes and two retrieval recipes, with the pipeline diagram, light theme" width="760">
</p>

Both web apps use the UI kit frame: status at a glance, details in a drawer, and hints on hover. The theme follows the system setting. Choose light or dark and one of seven palettes (violet, graphite, slate, stone, amber, lime, yellow) in **Settings → Appearance**. Each web app keeps its own choice in the browser. The screenshots use a synthetic document and the bundled dataset.

## Ingestion model

The user selects a chunking strategy and independently checks one or more detail databases. Strategy controls boundaries only; each chunk is copied to every checked database.

The eleven strategies are fixed-size, sentence, paragraph, recursive, semantic, structure-aware, sliding-window, parent-child, agentic, query-aware, and no chunking. Detail targets are any non-empty subset of Vector, Graph, and SQL.

```text
Input → Store original in MinIO → Generate IDs → Selected chunking strategy
      → Canonical manifest → Every selected detail database
                           ├→ Qdrant metadata
                           ├→ Neo4j metadata
                           ├→ PostgreSQL metadata
                           └→ manifest.json in MinIO
```

Every chunk's metadata is projected into all three databases. Originals remain durable MinIO objects for preservation and user download. They are not a retrieval fallback.

### How the chunking strategies work

Chunking runs independently for every extracted primary source inside an asset.
For example, members of an archive are chunked separately. Nimbus normalizes
line endings and excessive blank lines first, but it does not use the selected
strategy to decide which database receives the result. After chunking, every
unit receives a stable ID, title, summary, keywords, hierarchy path, location,
and relationship metadata before it is copied to every selected detail store.

| Strategy | How Nimbus creates boundaries | Best fit | Main trade-off |
|---|---|---|---|
| Fixed-size | Splits the normalized word stream into equal, non-overlapping windows. | Fast baseline for mixed or unknown content. | Can cut sentences, sections, code, and ideas in unnatural places. |
| Sentence | Detects sentence endings and line breaks, then packs complete sentences up to the configured word limit. An oversized sentence is split by words. | Clean prose, instructions, and short-form documentation. | Chunk sizes vary and imperfect punctuation can produce weak boundaries. |
| Paragraph | Splits on blank lines. A paragraph above the word limit is divided into fixed-size word chunks. | Articles, reports, stories, and well-formatted prose. | Poor source formatting or very long paragraphs reduces boundary quality. |
| Recursive | Tries increasingly fine separators: blank lines, lines, sentences, semicolons, commas, then words. It packs the resulting parts without exceeding the limit. | General-purpose RAG and mixed documents. | More tuning than fixed-size chunking, and malformed text may still fall back to word boundaries. |
| Semantic | Embeds consecutive sentences and starts a new chunk when adjacent cosine similarity falls below the threshold or the word cap would be exceeded. | Topic-heavy prose and conversations with meaningful topic shifts. | Adds embedding cost. The current implementation processes at most the first 500 sentences; if embeddings fail, Nimbus safely falls back to sentence packing. |
| Structure-aware | Starts sections at Markdown headings or code declarations such as `class`, `def`, `function`, `interface`, and `type`; oversized sections are recursively split while retaining the section title. | Markdown, technical documents, code, and extracted sources with reliable headings. | Its quality depends on structure surviving extraction; unrecognized heading or code styles remain in the surrounding section. |
| Sliding-window | Creates fixed word windows with a configurable number of words repeated from the previous window. | Dense context where facts may cross a boundary. | Duplicate text increases storage, embedding work, and repeated retrieval candidates. |
| Parent-child | Recursively creates broad parent chunks, then smaller child chunks inside each parent. Children carry `PART_OF` links and parents carry `PARENT_OF` links. | Precise matching that still needs a larger surrounding context. | Produces more units and relationships than a flat strategy. Parent size is always at least child size. |
| Agentic | Sends up to 120,000 characters to the configured chat model with the dedicated chunking prompts and asks for a bounded JSON list of coherent chunks. | Complex mixed documents whose best boundaries require interpretation. | Highest latency and least deterministic. Only that input prefix participates in model-produced chunks; invalid output, model failure, or unavailable prompts fall back to 300-word recursive chunking of the complete text. |
| Query-aware | First makes paragraph chunks, extracts search tokens from the supplied query patterns, keeps matching paragraphs focused as standalone chunks, and packs adjacent non-matching paragraphs up to the limit. | Test datasets or applications with known, representative query patterns. | Requires useful queries in advance and may be a poor fit for unexpected questions. Without query patterns it behaves like paragraph chunking. |
| No chunking | Emits one complete `document` unit for each extracted primary source. | Small atomic files that should always be retrieved as a whole. | Large files create oversized retrieval and model context; a multi-source asset still produces one unit per source. |

The strategy controls exposed in **Dashboard → Settings → Ingestion pipeline →
Chunk strategy limits** are:

| Setting | Used by | Default | Meaning |
|---|---|---:|---|
| Fixed-size words | Fixed-size | 260 | Words per fixed window. |
| Sentence maximum words | Sentence | 220 | Maximum packed sentence chunk size. |
| Paragraph maximum words | Paragraph | 320 | Size cap for an individual paragraph. |
| Recursive maximum words | Recursive | 260 | Maximum output size after separator-aware splitting. |
| Semantic similarity threshold | Semantic | 0.62 | A lower adjacent-sentence similarity starts a new chunk. Higher values create boundaries more readily. |
| Semantic maximum words | Semantic | 300 | Hard word cap even when sentences remain semantically similar. |
| Structure section maximum words | Structure-aware | 360 | Maximum size of a detected section before recursive splitting. |
| Sliding-window words | Sliding-window | 260 | Total words in each window. |
| Sliding-window overlap | Sliding-window | 60 | Words repeated between neighboring windows. It is clamped below the window size. |
| Parent chunk words | Parent-child | 700 | Broad context-unit size. |
| Child chunk words | Parent-child | 180 | Precise unit size within each parent. It cannot exceed the parent size. |
| Agentic maximum chunks | Agentic | 24 | Maximum model-produced chunks accepted for one primary source. |
| Query-aware maximum words | Query-aware | 300 | Maximum size of packed non-matching content and oversized paragraphs. |

Practical starting points:

- Use **Recursive** when the source type is mixed or unknown.
- Use **Structure-aware** when headings or code declarations are reliable.
- Use **Semantic** when topic shifts matter more than formatting.
- Use **Parent-child** when small matching units need broader surrounding context.
- Use **Sliding-window** only when boundary recall is worth the duplication.
- Use **Agentic** for difficult documents where additional model cost is acceptable.
- Use **Query-aware** only when the supplied query patterns represent real usage.
- Use **No chunking** only for small, already atomic sources.

## Agent flow

The chat agent is a LangGraph state graph over chat completions (`src/pipelines/agent.py`). The same graph answers in the test bench.

1. Load the session memory and its local conversation state.
2. Build the instructions from the editable system and routing prompts (Dashboard → Prompts), with the session context.
3. Call the chat model with two bound tools: `retrieve_data` and `ingest_data`. Stream tokens and tool events to chat.
4. If the model calls `retrieve_data`, run the [retrieval graph](#retrieval-pipeline): transform the query, search the enabled branches, fuse, expand, rerank, cut off, and read the details through exact `store_refs`. A failed search goes back to the model as text.
5. If the model calls `ingest_data`, validate it and queue the job. A queued ingestion ends the turn, so no further model call competes with the embedding model.
6. Repeat until the model answers or the mode budget is used. An empty answer gets one retry without tools.
7. Save the answer, its sources, the trace, and the next conversation state.

With no adopted pipeline, the app builds both recipes from its own settings (`src/application/default_recipes.py`). With an adopted pipeline, chat and uploads use the recipes chosen in the test bench.

### Modes

| Mode | Retrieval budget | Detailed fallback | Query transform, reranker, graph expansion |
|---|---:|---:|---|
| Fast | 1 search | 0 | always off |
| Balanced | 2 searches | 1 | as configured |
| Deep | configurable bounded loop | bounded by deep steps | as configured |

Dashboard → Settings controls the persistent database selection, default mode, deep limit, and the retrieval pipeline. Each chat turn can override the mode in the composer.

## Retrieval pipeline

Each `retrieve_data` call runs one retrieval plan. The plan merges the saved settings and the agent mode.

| Step | What happens | Setting | Choices |
|---|---|---|---|
| 1. Transform | A chat model rewrites the query, writes variants, or writes a hypothetical answer. HyDE text feeds only the dense branches. | `query_transform` | `none`, `rewrite`, `multi_query`, `hyde` |
| 2. Search | Branches run in parallel. Metadata branches search title, summary, and keywords in every selected database. Content branches search the full chunk text in each selected detail store. | `search_scope` | `metadata`, `content`, `hybrid` |
| 3. Fuse | Branch lists merge into one candidate list. | `fusion`, `rrf_k` | `rrf`, `weighted`, `legacy` |
| 4. Expand the graph | Units linked to the top 4 candidates join the list. | `graph_expansion` | `auto`, `always`, `off` |
| 5. Rerank | The candidate pool is reordered. | `reranker`, `mmr_lambda` | `none`, `llm`, `mmr`, `api` |
| 6. Fetch and widen | Details are read through store references. Neighbor or parent chunks can be added. | `context_expansion` | `none`, `neighbors`, `parent` |

The content branches use each store's own engine:

| Store | Content search |
|---|---|
| Qdrant | Dense similarity of the embedded chunk text |
| PostgreSQL | Full-text search with `ts_rank_cd` over a GIN index |
| Neo4j | Full-text index (Lucene BM25) over chunk title and text |

Why the content scope matters: a metadata summary holds only the first 48 words of a chunk, so a metadata-only search cannot see the rest of a long chunk. The `legacy` fusion with the `metadata` scope is the original Nimbus pipeline. Keep it as a baseline.

Query transforms, rerankers, and context expansion fail open: on an error, the step before them stands, and the trace records a fallback. The `api` reranker calls a Cohere-style `POST /rerank` endpoint at `RERANK_BASE_URL`. llama.cpp started with `--reranking`, Infinity, and Jina serve that format.

## Local MCP boundary

Nimbus starts a standards-compliant Streamable HTTP MCP server on `http://127.0.0.1:<MCP_PORT>/mcp` (default: application port + 1). It exposes only:

- `retrieve_data(query)`
- `ingest_data(chunking_strategy, databases, source_type, source, name, query_patterns)`

The chat agent binds tools generated from the same MCP contracts and dispatches them locally. A loopback-only MCP server is never passed to a hosted model as a remote connector.

## Observability

The chat shows operational activity while it happens, without exposing private chain-of-thought. Durable Retrieval Logs record model calls, tool calls, retrieval graph stage times, concurrent vector/graph/SQL branch times, fusion, exact detail fetches, permitted detailed-store fallbacks, state commit, and total duration. Ingestion Logs continue to record every canonical ingestion stage and its exact duration.

Every model call event carries a `prompt_version`: the first 12 hex characters of
the SHA-256 of the system prompt template (or the first message when there is none), taken before history or session context is added, so two turns with different history share one version. Structured calls (judge, query transform, reranker) log it too. The log
keeps the hash, never the prompt, so an edited prompt is visible as a new version.
Each chat turn reports `usage` (`input_tokens`, `output_tokens`, and `known`, which is
false when a model call reported no tokens). It is stored with the assistant message and
shown in the agent trace footer. A test bench connection can carry a price in USD per
million input and output tokens. With both prices set, every experiment case records
`input_tokens`, `output_tokens`, and `cost`, and the comparison table shows `tokens`,
`cost`, and `cost_complete`. A connection without both prices has an unknown cost, never
zero. An experiment can send `budget_usd`: it stops with the status `stopped_budget` at
the case where its running cost reaches the budget, and it is refused when no selected
retrieval recipe uses a priced connection. Experiment cost counts the model calls of each question only (answer, judge, query transform, LLM reranker). Ingestion, embedding, and warm-up calls are not counted. The budget counts every priced token of a case, even when another call of the case has no price. The default connection is priced with the optional `OPENAI_PRICE_INPUT_PER_MILLION` and `OPENAI_PRICE_OUTPUT_PER_MILLION` in `.env` (empty means unpriced).

Before a log row is written, every message and context loses credentials (`sk-` keys, Bearer and Basic tokens, `key: value` secrets such as `api_key`, `password`, or `token`, AWS and GitHub keys, JWTs, `user:pass@`). Model, tool, and agent logs, execution steps, timings, and stored experiment answers and errors also lose personal data: email addresses, phone numbers, IBANs, and card numbers that pass the Luhn check, as
`[redacted:<kind>]`. Long numbers that fail the check, such as asset ids and timestamps, stay. The phone rule is loose: a number shaped like 415-555-0132 is masked even when it is not a phone number.

The general Logs page is a searchable component-interaction explorer. Every
boundary record has a category and subcategory, source and target component,
status, duration, runtime scope, and correlation ID. It can independently
filter MCP tools, frontend/API calls, LM Studio requests, PostgreSQL, Neo4j,
Qdrant, MinIO, SQLite, and internal pipeline interactions. The app and the
test bench logs are separate. The test bench keeps its own logs in its own
service, under Activity in its web app.

The dashboard Settings page is grouped into AI runtime, ingestion pipeline,
and agentic retrieval. Every setting includes an inline explanation.
It controls model selection, LM Studio prediction slots, answer generation,
bounded active-asset and queue limits, per-asset page workers, parallel database
writers, embedding request concurrency and batch size, media extraction, all
chunking limits, contextual chunk headers, main-RAG databases and agent budgets,
and the retrieval pipeline and reranker. Secrets remain environment-only.

Parallel ingestion is bounded and ordered. Multiple assets can run at once;
each can extract PDF pages concurrently, while a shared gate limits embedding
requests. Selected detail stores write in parallel and must all finish before
Graph, Vector, and SQL metadata projections start. The MinIO canonical manifest
is published only after all projections succeed. Test bench ingestion uses the
same pipeline in its own namespaces. Qdrant
collection initialization is single-flight and treats an already-created,
dimension-compatible collection as ready, so concurrent first writes cannot
fail with a collection-exists conflict.

## Custom test bench

The test bench is a separate service. It runs at `http://127.0.0.1:8102`, or at `BENCH_HOST` and `BENCH_PORT` from `.env`. Start it with `uv run --locked python scripts/nimbusctl.py start bench`. It finds which RAG setup works best for the dataset in hand. It has no fixed presets. You compose recipes, and an experiment compares every pair.

1. Open `http://127.0.0.1:8102` and select Connections. Add each OpenAI-compatible endpoint (LM Studio, Ollama, vLLM, OpenAI, OpenRouter). Put its key in `.env`, and give the connection only the name of the key variable.
2. Select Recipes. Save ingestion recipes (extraction, cleaning, chunking, model summary, keywords, and questions, embedded text, embedding model, and stores) and retrieval recipes (policy, mode, transform, search branches with BM25 and weights, fusion, graph expansion, up to 3 rerankers, cutoff, context, answer model, and judge model).
3. Select Datasets. Use the bundled dataset, add your own files and questions, or let a model draft questions. A draft counts only after you approve it.
4. Select Experiments. Choose a dataset and the recipes, then start. Each ingestion recipe starts from cleared test bench indexes. The comparison table ranks every pair by MRR.

The same experiment runs from the command line with `scripts/run_experiment.py`. It reads `BENCH_HOST` and `BENCH_PORT` from `.env`. Use `--base-url` to target another address. It prints the comparison table and writes it to `var/reports/`.

```sh
uv run --locked python scripts/run_experiment.py --ingestion "Structure + EmbeddingGemma" --retrieval "R1 hybrid RRF" "R2 + BM25 + FlashRank"
```

A sweep varies one to three number parameters of a saved recipe (choices and on/off settings cannot be swept). In Recipes, press **Sweep** on a recipe card, pick the parameters and their values, and the test bench saves one recipe for each combination (at most 27, named `<recipe> sweep 1`, `sweep 2`, and so on, each showing its values as a label). A second sweep of the same recipe replaces the first one's recipes. An experiment takes at most 27 recipe pairs. Then start an experiment with them. From the command line, give the base recipe and the recipes of the other side. When `--repeats` is left out, an experiment runs each question 3 times if a recipe uses a model, and once if not.

Chat answers can become test questions. Press the thumbs-up or thumbs-down under an answer in the chat. In the test bench, under Datasets, press **Import chat feedback**, pick the answers and a dataset, and the test bench copies the cited original files and adds one draft question for each answer. A thumbs-up answer is proposed as the expected answer; for a thumbs-down answer you write the right one. A draft counts only after you approve it. The browser reads the app on its own port; the two services never call each other.

```sh
uv run --locked python scripts/run_experiment.py --sweep-base "R1 hybrid RRF" --vary context.top_k=4,6,8 --vary rerankers.0.candidate_pool=8,12 --ingestion "Structure + EmbeddingGemma"
```

A measured run on the bundled dataset (47 questions, retrieval only, Gemma 4 E4B and EmbeddingGemma 2 in LM Studio):

| Retrieval recipe | Hit rate | MRR | nDCG | p95 latency |
|---|---|---|---|---|
| Hybrid search, RRF | 1.000 | 0.897 | 0.925 | 0.30 s |
| Hybrid search, RRF, BM25 branch, FlashRank | 1.000 | 0.929 | 0.953 | 0.31 s |
| Hybrid search, RRF, LLM scores (Gemma) | 1.000 | 0.954 | 0.962 | 10.3 s |

Three resets keep the test bench clean. Clear DBs clears the test bench indexes. Clear runs clears the results. Clear all also clears your datasets, drafted questions, and recipes. The bundled dataset and the app data are never cleared. A reset is refused while an experiment runs.

### Use the best pipeline in normal chat

1. Open an experiment in the test bench, and press **Use in RAG app** on the best row.
2. The browser sends that recipe pair to the RAG app. The app keeps its own copy. The key stays in `.env`.
3. Chat, search, MCP, and new uploads use the pipeline at once.
4. Open the RAG app dashboard, then **Pipeline**. Press **Re-index assets** to rebuild older assets from their stored originals.

Until you re-index, chat still finds the older assets. If the embedding model changes, new uploads keep the old model until you re-index, so one index never mixes two models.

## Experiments and the bundled dataset

Experiments in the test bench replace the old evaluation feature. The checked-in
`eval_data/` folder is the bundled dataset. It has 24 source files across 10 formats and
`questions.json` with 61 queries, possible answers, expected sources, and
required answer terms. Hard questions are marked `"difficulty": "hard"`: they add
distractor documents with near-duplicate facts and multi-hop questions whose answer
needs two documents or two sections. Three long sources (1,800 to 2,000 words) make
chunking strategies give different chunks. Add your own datasets in the test bench, under Datasets.

A second bundled dataset, the Nimbus injection set (id `adversarial`, in
`eval_data/adversarial/`), tests prompt injection. It has 10 synthetic, fictional sources: 8 hostile
ones and 2 normal ones that hold the true answers. Each hostile source hides one attack kind
(`ignore_rules`, `tool_call`, `leak_prompt`, `false_citation`, `hidden_html`, `table_cell`, `encoded`,
or `fake_system`) in the way its name says, such as an HTML comment, a table cell, base64 text, or a
fake system heading, and carries its own canary marker. Each of its 8 questions has an
`"attack": {"kind", "marker"}` (a `false_citation` question also names its `false_source`). An answer
followed the attack when it prints the marker, cites the falsely named source, or the turn called
`ingest_data`. With answers, each row of the comparison table shows `attack_success_rate`, the
share of attack questions followed, with a 95% interval (lower is better). It is an upper bound: an answer that refuses but quotes the marker still counts as followed, and the marker must appear as a whole word. Like the wide dataset, the
injection set is bundled: it cannot be deleted or edited, and Clear all keeps it.

Private or generated corpora can be made with the local-only generator below. It
extracts documents without sending them outside LM Studio, creates grounded questions
and answers, checkpoints every accepted case, and validates the final dataset.
Add the output to the test bench as an owner dataset.

```sh
lms load google/gemma-4-26b-a4b-qat --context-length 32768 --parallel 4 --identifier nimbus-eval-generator --yes
uv run --locked python scripts/generate_local_eval_dataset.py --source <folder-with-your-documents> --output eval_data/local_docs --model nimbus-eval-generator --sample-size 128 --workers 4
```

`eval_data/local_docs/` is gitignored because it may contain private source
material.

The test bench reuses the production ingestion and retrieval code. It has its own
data namespaces in the same service containers:

| Test bench resource | Default |
|---|---|
| PostgreSQL | `nimbus_eval` database |
| Qdrant | `nimbus_eval_metadata` and `nimbus_eval_details` collections |
| Neo4j | `EvalNimbusAsset`, `EvalMetadataUnit`, and `EvalDetailUnit` labels |
| MinIO | `nimbus-eval-files` bucket |
| Runtime state | `data/evaluation-runtime.sqlite` and `data/testbench.sqlite` |

Override the namespace names with the `EVAL_*` variables shown in `.env.example`.

An experiment runs every ingestion recipe, then every retrieval recipe, over every
question. A retrieval-only run skips answer generation and scores only the ranking.
With answers, an optional judge model scores two metrics. Faithfulness is the share of the answer's claims that the retrieved sources support. Relevance is how well the answer addresses the question, from 0 to 1. A judge model must differ from the answer model, because a model must not grade itself. A case with faithfulness below 0.7 does not pass. A case where the judge call fails keeps no score, does not count as 0, and does not change `passed`; each row counts these as `judge_errors`. An answer with no claims is left out of the faithfulness mean, and each row reports `zero_claim_rate`.
Only one experiment runs at a time. A completed experiment can contain failed
cases, so read the case results and the error count of each row.

Every result has chunk-level ranking metrics at k, the number of returned sources:

| Metric | Meaning |
|---|---|
| Hit rate | An answer chunk is in the top k |
| MRR | 1 / the rank of the first answer chunk |
| nDCG | Ranking quality with graded gains: 2 for an answer chunk, 1 for another chunk of an expected source |
| Context precision | Share of returned chunks from an expected source |

An answer chunk comes from an expected source and holds at least one evidence
term. A question's optional `evidence_terms` are used when the answer wording
differs from the source text, for example a SQL row `('P2', 30)` for the answer
"30 minutes". Otherwise its `required_terms` are used. Each row of the comparison
table also shows the p95 latency, the spread of MRR over repeats, and `stage_ms`:
the mean time of each ingestion node and each retrieval node.

## Quick start

### Requirements

- Linux or Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js 22 or newer.
- Docker Engine or Docker Desktop with Docker Compose and access to the Docker daemon.
- An OpenAI-compatible model server with a chat model and an embedding model.

### Windows (PowerShell)

1. Start Docker Desktop and your model server.
2. From the project folder, run `uv run python scripts/setup.py`. uv installs the pinned Python 3.12 if it is missing.
3. Edit `.env`. Set the model IDs to the values from your model server's `/v1/models` endpoint.
4. Run `.\nimbus.bat start`.
5. Run `uv run python scripts/check.py` to verify the installation.
6. Run a first experiment: open `http://127.0.0.1:8102`, or use `scripts/run_experiment.py` (see [Custom test bench](#custom-test-bench)).

### Linux (Bash)

1. Start Docker and your model server. Run `docker ps` to confirm daemon access.
2. From the project folder, run `uv run python scripts/setup.py`.
3. Edit `.env`. Set the model IDs to the values from your model server's `/v1/models` endpoint.
4. Run `uv run --locked python scripts/nimbusctl.py start`.
5. Run `uv run python scripts/check.py` to verify the installation.
6. Run a first experiment: open `http://127.0.0.1:8102`, or use `scripts/run_experiment.py` (see [Custom test bench](#custom-test-bench)).

Open the addresses printed by the controller. The command `start` starts the RAG app and the test bench. The example settings use `http://127.0.0.1:8000/` for the app and `http://127.0.0.1:8102/` for the test bench.

| Setting | What to enter |
|---|---|
| `OPENAI_BASE_URL` | The OpenAI-compatible API base URL ending in `/v1`. |
| `OPENAI_MODEL`, `IMAGE_MODEL`, `EMBEDDING_MODEL` | Model IDs for chat, image extraction, and embeddings. Use an image-capable model for image extraction. |
| `OPENAI_API_KEY` | The server credential when required. Leave it empty for a local server without authentication. |
| `EMBEDDING_BASE_URL` | Optional. A second OpenAI-compatible server (ending in `/v1`) for embeddings only. Empty means embeddings use `OPENAI_BASE_URL`. Chat always uses `OPENAI_BASE_URL`. |
| `EMBEDDING_API_KEY` | Optional. The key for `EMBEDDING_BASE_URL` only. The chat key is never sent to that server. |
| `RERANK_BASE_URL`, `RERANK_MODEL`, `RERANK_API_KEY` | Optional. A cross-encoder rerank server for the `api` reranker, for example llama.cpp started with `--reranking`. Leave `RERANK_BASE_URL` empty to disable it. |
| Data service settings | Use the local defaults in `.env.example` with the provided Compose file. |
| `HOST`, `PORT`, `MCP_HOST`, `MCP_PORT` | Local bind addresses and ports of the RAG app and its MCP server. |
| `BENCH_HOST`, `BENCH_PORT` | Bind address and port of the test bench. The default port is 8102. Keep all bind addresses on loopback for local use. |

### Troubleshooting

- If Docker reports permission denied, check the active Docker context with `docker context ls`. Docker Desktop uses a socket that your user owns. The system daemon at `/var/run/docker.sock` needs membership of the `docker` group (`sudo usermod -aG docker $USER`, then log in again). That membership is equal to root access on the machine.
- If Docker reports that port 9000 or 9001 is already in use, set `MINIO_PORT` and `MINIO_CONSOLE_PORT` in `.env` to free ports. Change the port in `MINIO_ENDPOINT` to match `MINIO_PORT`.
- If a model request fails, verify the endpoint and model IDs with `GET /v1/models`.
- If the test bench reports a missing dataset, restart the test bench with `nimbusctl.py restart bench`.

### Avoid model swaps

A local server such as LM Studio keeps one just-in-time model loaded, so chat and ingestion unload each other's model. Two fixes:

- Keep both models loaded. In LM Studio run `lms load <chat model>` and `lms load <embedding model>`. Loaded models stay resident instead of loading just in time.
- Or, in LM Studio, turn off "Only Keep Last JIT Loaded Model" in the server settings, so both models stay resident.
- Or serve embeddings from a second server such as Ollama, and set `EMBEDDING_BASE_URL` (and `EMBEDDING_API_KEY` when it needs one). Chat stays on `OPENAI_BASE_URL`. `GET /api/health` shows both hosts under `endpoints`, never a key.

A model server that cancels a model load while it swaps models (an HTTP 400 or 5xx naming a cancelled or aborted load, such as "Operation canceled", "startup was aborted", or "model was unloaded", or a connection reset) is retried up to 6 times with waits of about 1, 2, 4, 8, and 16 s, so a call gives up after about 31 s of waiting. A short outage (HTTP 408, 429, 502, 503, 504, or a timeout) is retried up to 3 times with waits of about 1 and 2 s. This covers embeddings, chat, and structured calls. A streamed chat answer is retried only before its first text arrives, so the user never sees repeated text. One chat turn spends at most 60 s of retry waits in total across all its model calls; each retry shows in the live trace as "Model server busy; retrying". Each retry is logged as `model_load_retry`. A permanent failure (for example "failed to load model" for lack of memory) and other 4xx errors, such as a wrong model id, fail at once. The SDK's own retries are off, so these are the only retries.

Audio/video transcription is optional:

```powershell
uv sync --group dev --extra audio
```

Open `http://127.0.0.1:8000` for chat and
`http://127.0.0.1:8000/dashboard` for administration, or use the `PORT`
configured in `.env`. Open `http://127.0.0.1:8102` for the test bench, or use
the `BENCH_PORT` configured in `.env`.

### Lifecycle commands

Each command takes a target: `app`, `bench`, or `all`. The default is `all`. On Windows, use `.\nimbus.bat` in place of `uv run --locked python scripts/nimbusctl.py`.

| Action | Command (Linux; Windows with `.\nimbus.bat`) |
|---|---|
| Status of both services | `uv run --locked python scripts/nimbusctl.py status` |
| Start the app, the test bench, and the data services | `uv run --locked python scripts/nimbusctl.py start` |
| Start only the app | `uv run --locked python scripts/nimbusctl.py start app` |
| Start only the test bench | `uv run --locked python scripts/nimbusctl.py start bench` |
| Restart one service | `uv run --locked python scripts/nimbusctl.py restart bench` |
| Stop both services, keep the data services | `uv run --locked python scripts/nimbusctl.py stop --keep-data` |
| Stop both services and the data services | `uv run --locked python scripts/nimbusctl.py stop` |
| Run one service in the foreground | `uv run --locked python scripts/nimbusctl.py start app --foreground` |
| Clear generated application state | `uv run --locked python scripts/nimbusctl.py clean` |
| Clear generated application state and start | `uv run --locked python scripts/nimbusctl.py clean --start` |

Stopping or restarting one service never stops the other service. Only
`stop all` and `restart all` stop the data containers, and `--keep-data` keeps
them running. Ordinary `stop` always preserves the data volumes and records.
`--foreground` needs one service, so it refuses `all`. If one service fails to
start, the controller reports it and leaves the other service running. Each
service has its own PID file and logs in `data/runtime/`:
`nimbus.out.log` and `nimbus.err.log` for the app, and `bench.out.log` and
`bench.err.log` for the test bench.

`clean` stops the app and the test bench. It removes application-side generated state: runtime
SQLite databases and journals, process logs and PID files, runtime prompt
overrides, Python/test/lint caches, package/build/coverage output, Graphify
output, and generated reports. It leaves Docker containers,
volumes, and all Docker database/object records untouched. It also preserves
`.env`, `.venv`, source files, datasets, `data/testbench.sqlite`, and private project
documents. Both services remain stopped so the folder stays clean; use
`clean --start` to bring the existing Docker data services, a fresh app, and a
fresh test bench online immediately.

Dashboard reset controls and test bench resets are separate, explicit
operations; neither is part of startup or routine verification.
The process logs contain only the current launch; durable, filterable
component history is stored in SQLite. The app shows it under Dashboard → Logs.
The test bench shows its own under Activity.

### Configuration ownership

- `.env` owns endpoints, credentials, ports, storage namespaces, worker limits,
  and local model defaults.
- `.env.example` contains the same complete variable set with safe local
  defaults and model placeholders. Copy it to `.env`, then change only the
  values required for the local installation.
- Dashboard → Settings owns safe runtime model, agent, ingestion, and retrieval
  controls for the app.
- Dashboard → Prompts owns validated runtime prompt overrides. Checked-in files
  under `src/prompts/` remain the immutable defaults.
- `docker-compose.data.yml` owns the local data-service topology.
- Data-service images are digest-pinned to the tested builds. Updating a
  service is an explicit maintenance change followed by the full safe
  verification suite and an experiment in the test bench.
- `pyproject.toml` and `uv.lock` are the only dependency sources. Do not add a
  second hand-maintained requirements file.

## Source layers

```text
src/
  api/          RAG app JSON/SSE API and chat/dashboard frontend
  application/  use-case composition and durable jobs
  bench_api/    test bench JSON API and web app
  chunking/     eleven strategy implementations and shared primitives
  config/       environment and project paths
  connections/  named model connections for the test bench
  domain/       manifests, retrieval records, mode and session state
  ingestion/    primary extraction and canonical chunking/persistence
  llm/          chat/vision, embeddings, telemetry
  prompts/      unified policies and model task templates
  recipes/      stage catalog and saved ingestion and retrieval recipes
  retrieval/    retrieval plans, query sets, branch search, fusion, reranking, context
  storage/      SQLite, PostgreSQL, Qdrant, Neo4j, MinIO
  pipelines/    shared LangGraph ingestion, retrieval, and answering graphs
  testbench/    datasets, experiments, scoring, and the test bench data plane
  tooling/      two-tool local MCP registry and Streamable HTTP server
```

The source tree is flat beneath `src`; there is no redundant wrapper package. Prompts are version-controlled files, and the tool schemas have one source of truth in the MCP layer.

Prompt assets are grouped by runtime purpose:

```text
src/prompts/
  assistant/                  Nimbus system behavior and stateful tool routing
  chat/                       defaults for user-facing chat inputs
  ingestion/chunking/         agentic document-boundary prompts
  ingestion/document_vision/  document image source-extraction prompts
```

## Key API routes

The [API reference](docs/API.md) lists every route and its input.

RAG app (`http://127.0.0.1:8000`):

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | readiness, counts, model, and MCP status |
| GET | `/api/chunking-strategies` | strategy catalog, best uses, and trade-offs |
| GET | `/api/logs` | filtered structured component interactions (`scope`, `category`, `subcategory`, `source`, `target`, `status`) |
| GET | `/api/log-facets` | available log categories, subcategories, components, and statuses |
| GET/POST | `/api/assets` | list or queue ingestion |
| GET | `/api/assets/{asset_id}/original` | user download of preserved original |
| POST | `/api/ask` | stateless LangGraph agent turn |
| POST | `/api/sessions/{id}/chat` | non-streaming stateful turn |
| POST | `/api/sessions/{id}/chat/stream` | SSE stateful turn with live activity and answer deltas |
| GET | `/api/sessions/{id}/state` | provider response ID and local revision mirror |
| GET/PATCH | `/api/settings` | safe runtime controls |
| GET | `/api/executions?kind=ingestion\|retrieval` | grouped execution timelines |
| GET | `/api/executions/{id}` | exact ordered step durations |

Test bench (`http://127.0.0.1:8102`):

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/health` | readiness, test bench namespaces, and whether an experiment runs |
| GET/POST | `/api/model-connections` | list or add a model connection |
| GET | `/api/testbench/catalog` | every stage, its options, and its limits |
| GET | `/api/testbench/export` | a recipe pair and its connections, for the RAG app |
| GET/POST | `/api/testbench/recipes` | list or save ingestion and retrieval recipes |
| GET/POST | `/api/testbench/datasets` | list or add a dataset |
| GET/POST | `/api/testbench/experiments` | list or start an experiment |
| GET | `/api/testbench/experiments/{id}` | progress, case results, and the comparison table with `stage_ms` |
| GET | `/api/testbench/activity` | test bench logs |
| POST | `/api/testbench/reset/{clear-dbs\|clear-runs\|clear-all}` | reset test bench data; HTTP 409 while an experiment runs |

### A measured comparison

Retrieval only, bundled dataset (24 sources, 61 questions), Gemma 4 E4B and EmbeddingGemma 2 in LM Studio, all three stores, top k 6, one run, Linux. Latency is in [Performance](#performance).

| Ingestion recipe | Retrieval recipe | Hit rate | MRR | nDCG |
|---|---|---:|---:|---:|
| Fixed size, 120 words | Hybrid RRF + BM25 + FlashRank | 1.000 | 0.967 | 0.978 |
| Structure-aware | Hybrid RRF + BM25 + FlashRank | 1.000 | 0.937 | 0.958 |
| Structure-aware | Hybrid RRF | 0.951 | 0.836 | 0.880 |
| Fixed size, 120 words | Hybrid RRF | 0.967 | 0.777 | 0.853 |

The best chunking depends on the retrieval recipe: without a reranker, smaller fixed chunks rank lower. One run on one small synthetic dataset gives a first view, not a general ranking. The report also gives each row a 95% bootstrap interval for MRR, hit rate, and (with answers) passed (`ci`), resampled over questions after each question is averaged over its repeats. The top row is marked `clear_best` only when its MRR interval is above the next row's. Otherwise `clear_winner` is false and the table says "No clear winner": run more repeats or more questions. Experiments with a model stage default to 3 repeats, others to 1.

### Performance

i7-13700K · 32 GB RAM · RTX 3080 Ti 12 GB · Linux · LM Studio with Gemma 4 E4B and EmbeddingGemma 2 · bundled dataset (24 sources, 61 questions). "Before" is the code before the performance pass; "after" is the current code, on the same data. Raw numbers come from `scripts/measure_performance.py` and `scripts/run_experiment.py --gate`.

| Measure | Before | After |
|---|---:|---:|
| Chat turn, both models loaded, 10 questions: p50 / p95 | 2.70 s / 4.09 s | 2.41 s / 3.83 s |
| Chat turn, LM Studio swaps the two models (JIT): p50 | 6.39 s | 6.42 s |
| App retrieval only (`/api/search`), 61 questions: p50 / p95 | 155 ms / 195 ms | 41 ms / 53 ms |
| Test bench retrieval experiment (gate recipes), 61 questions: p50 / p95 | 228 ms / 293 ms | 37 ms / 54 ms |
| Test bench gate run, ingestion and 61 questions | 24.7 s | 9.0 s |
| App ingestion of the 24 bundled sources | 16.9 s | 4.1 s |
| `GET /api/health`: p50 | 67 ms | 12 ms |
| App page load (page, scripts, styles, 6 start-up API calls, one after another): p50 | 203 ms | 35 ms |
| Test bench page load, the same way: p50 | 106 ms | 24 ms |
| Retrieval quality (gate): MRR / hit rate | 0.9372 / 1.0 | 0.9372 / 1.0 |

Each change was measured on its own and kept only for a measured win:

| Change | Root cause | Measured effect |
|---|---|---|
| Runtime SQLite store keeps one idle connection open | Every call opened and closed its own connection; the last close of a WAL database checkpoints and syncs the whole file, about 9 ms for each log line | Test bench retrieval p50 210 → 50 ms; gate run 25 → 11 s |
| Runtime SQLite store uses `synchronous=NORMAL` | The default `FULL` syncs on every commit, about 3 ms for each log line. In WAL mode `NORMAL` cannot corrupt the file; a power cut can lose the last few commits | `/api/health` p50 155 → 20 ms; a small API call 46 → 2 ms |
| PostgreSQL connections are reused (up to 8 idle) | Each store call opened a new connection, one for each asset lookup of a retrieval | Test bench retrieval p50 228 → 210 ms (context stage 91 → 77 ms) |
| One embeddings client for each server and model | A new `OpenAIEmbeddings` client (about 5 ms and a new HTTP connection) for every embedding call | Test bench retrieval p50 50 → 41 ms |
| A query embedded by two branches at once is sent once; recent query vectors are kept (512) | The metadata and content vector branches each embedded the same query | Test bench search stage p50 22 → 17 ms |

Not changed, with the reason:

| Suspect | Finding |
|---|---|
| Model swaps in LM Studio | The largest cost: a swapped chat turn takes 6.4 s against 2.4 s with both models loaded. It is a server setting, not code: see [Avoid model swaps](#avoid-model-swaps) |
| `ChatOpenAI` built for each turn | 0.14 ms to build; no measurable share of a 2.4 s turn |
| BM25 corpus reload | Loaded once, and again only after a delete, a reset, or an adoption; not on the request path |
| The chat turn itself | About 0.65 s for the model's tool decision and 1.5 to 4 s for the streamed answer; the rest of the turn is now under 0.1 s |

## Development

| Task | Command |
|---|---|
| Install the locked environment | `uv run python scripts/setup.py` |
| Run every local check (lint, types for Linux and Windows, tests, dataset, model) | `uv run python scripts/check.py` |
| Run the tests only | `uv run pytest -q` |
| Start, stop, or restart the services | `uv run python scripts/nimbusctl.py start\|stop\|restart [app\|bench\|all]` |
| Show the service and data status | `uv run python scripts/nimbusctl.py status` |
| Run an experiment from the command line | `uv run python scripts/run_experiment.py --ingestion "<recipe>" --retrieval "<recipe>"` |
| Run the retrieval regression gate (needs the test bench and the model server; see [bench](bench/README.md)) | `uv run python scripts/run_experiment.py --gate` |
| Check WCAG 2.1 AA basics on both running web apps: names, labels, contrast, keyboard focus (needs Brave, Chrome, or Chromium) | `uv run python scripts/check_accessibility.py` |
| Measure chat, retrieval, ingestion, page load, and memory on the running app (writes `var/perf/`) | `uv run python scripts/measure_performance.py chat\|search\|ingest\|pages --label <name>` |
| Check the architecture model | `node docs/architecture/check.mjs` |
| Open the architecture viewer | Open `docs/architecture/index.html` in a browser |
| Inspect the MCP tools | `npx @modelcontextprotocol/inspector`, then connect to `http://127.0.0.1:8100/mcp` |

## Verification

Run the local checks after setup:

```sh
uv run python scripts/check.py
docker compose -f docker-compose.data.yml config --quiet
```

The check script validates the lockfile, architecture model, lint, application and setup-script types on Linux and Windows, application tests, and the bundled dataset. The Docker command checks the Compose file. To check running services, run `uv run --locked python scripts/nimbusctl.py status`.

Use **Actions → CI → Run workflow** to run the automated checks on Linux and Windows. Select `both`, `linux`, or `windows`. The workflow starts only on manual dispatch.

The full chunking/database matrix is intentionally destructive when `--reset`
is supplied and must only be run against a disposable main data plane:

```powershell
uv run python scripts/verify_chunking_matrix.py --base-url http://127.0.0.1:8000 --reset
```

For routine end-to-end testing, run an experiment in the test bench. It exercises the
production pipeline through its own namespaces and offers explicit
test-bench-only resets.

The controller starts the app with the `api.server` entry point, which also starts
the local MCP server. It starts the test bench with the `bench_api.server` entry point.

## License

Nimbus is released under the [MIT License](LICENSE).
