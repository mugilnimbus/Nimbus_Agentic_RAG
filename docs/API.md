# Nimbus API

Nimbus has two HTTP services. They share the data containers, but each has its own namespaces. Neither service calls the other.

| Service | Address | Start command | Part of this page |
|---|---|---|---|
| RAG app | `HOST` and `PORT` from `.env`. The default is `http://127.0.0.1:8000`. | `nimbusctl.py start app` | [RAG app API](#rag-app-api) |
| Test bench | `BENCH_HOST` and `BENCH_PORT` from `.env`. The default is `http://127.0.0.1:8102`. | `nimbusctl.py start bench` | [Test bench API](#test-bench-api) |

Send JSON with `Content-Type: application/json`. The chat stream uses server-sent events. Original downloads return bytes.

# RAG app API

## System

| Method and path | Input and result |
|---|---|
| `GET /api/health` | Returns `version` (the package version), application health, the active models, data service status, and the latest asset integrity report in `integrity`. |
| `GET /api/system` | Returns the health result and the model server status. |
| `GET /api/performance` | Returns timing summaries, model token totals, and `correction`: the thumbs-down share of the last 50 rated answers, with `threshold` (0.2) and `review_needed`. Optional `window_minutes` sets the window, from 1 to 10080. The default is 60. |
| `POST /api/reset` | Removes all app assets, records, and history. Send `{"confirm":true}`. Test bench storage is not changed. |


## Errors

Every error body on both services has two fields: `error`, a message for people, and `code`, a stable name for programs. Match on `code`, not on the message.

| HTTP status | `code` |
|---|---|
| 400 | `bad_request` |
| 403 | `forbidden` |
| 404 | `not_found` |
| 409 | `conflict` |
| 413 | `too_large` (the body is larger than `MAX_REQUEST_BYTES`, default 200 MiB) |
| 503 | `unavailable` |
| 500 | `internal` |

## Assets and retrieval

| Method and path | Input and result |
|---|---|
| `GET /api/chunking-strategies` | Lists the supported strategies with their best uses and trade-offs. |
| `GET /api/assets` | Lists indexed assets. Each asset has an `integrity` list of its problems. An empty list means no problem was found. |
| `POST /api/assets` | Queues an asset. Send `source_type`, the source payload, `chunking_strategy`, and `databases`. Returns HTTP 202 with `job_id`. |
| `GET /api/jobs` | Lists recent jobs. Optional `limit` sets the count. The default is 25. |
| `GET /api/jobs/{id}` | Returns the job status and error or result. |
| `GET /api/assets/{id}/manifest` | Returns the canonical asset manifest. |
| `GET /api/assets/{id}/history` | Returns the ingestion history of the asset. |
| `GET /api/assets/{id}/original` | Downloads the original bytes. |
| `DELETE /api/assets/{id}` | Removes the asset and its stored records. |
| `GET /api/search?q=...` | Runs the retrieval pipeline with the saved retrieval settings and the default mode. Optional `top_k` sets the result count. The default is 6. |
| `POST /api/ask` | Runs a stateless query. Send `question`, optional `top_k` from 1 to 20, and optional `mode`. Returns an answer and sources. |

A text asset uses `source_type: "text"` and a `text` field. `databases` accepts a nonempty selection of `vector`, `graph`, and `sql`. `mode` accepts `fast`, `balanced`, or `deep`.

## Chat and sessions

| Method and path | Input and result |
|---|---|
| `GET /api/sessions` | Lists sessions. |
| `POST /api/sessions` | Creates a session. Send an optional `title`. Returns HTTP 201. |
| `PATCH /api/sessions/{id}` | Renames a session. Send `title`. |
| `DELETE /api/sessions/{id}` | Deletes a session and its messages. |
| `GET /api/sessions/{id}/messages` | Lists saved messages. Each holds `rating` (`up`, `down`, or null) for a marked answer. |
| `POST /api/sessions/{id}/chat` | Sends `message` and optional `mode`. Optional `image_data`, `image_mime`, and `image_name` attach one image. Returns the saved messages and response metadata, including `usage`: `input_tokens`, `output_tokens`, and `known` (false when a model call reported no tokens). The same object is stored in the assistant message metadata. |
| `POST /api/sessions/{id}/chat/stream` | Takes the same input as `/chat`. Streams the chat turn and its activity. |
| `POST /api/messages/{id}/feedback` | Marks an assistant answer. Send `rating` (`up` or `down`) and an optional `note`. A second mark on the same answer replaces the first. Returns the feedback item. A bad rating returns HTTP 400, and an unknown or non-assistant message returns HTTP 404. |
| `GET /api/feedback` | Lists marked answers, newest first. Query `rating` (`up` or `down`) and `limit` (1 to 1000, default 200). Returns `{"feedback": [{message_id, session_id, rating, note, question, answer, sources: [{asset_id, asset_name, unit_id, title}], created_at}]}`. Sources hold no chunk text. A browser from the test bench origin (`BENCH_HOST`, `BENCH_PORT`) can call it, and `GET /api/assets/{id}/original`, cross-origin. Another site's origin returns HTTP 403. A request with no `Origin` header, or from the app's own origin, is allowed. |
| `GET /api/sessions/{id}/state` | Returns the saved response ID and session revision. |

## App pipeline

| Method and path | Input and result |
|---|---|
| `GET /api/pipeline` | Returns the adopted pipeline, the assets that need a re-index, and the current index embedding. `active` is false until a pipeline is adopted. |
| `POST /api/pipeline` | Adopts a pipeline. Send `ingestion`, `retrieval`, `connections`, and `source`. The app checks each recipe and connection. A value outside the catalog or a public `http` URL returns HTTP 400. Another site's origin returns HTTP 403. The test bench origin (`BENCH_HOST`, `BENCH_PORT`) can call this route from the browser. |
| `POST /api/pipeline/reindex` | Queues each stale asset from its stored original. A different embedding model clears the app vector collections first. Returns HTTP 202 with `queued`, `job_ids`, and `skipped`. |

## Settings and prompts

| Method and path | Input and result |
|---|---|
| `GET`, `PATCH /api/settings` | Reads or updates runtime settings. The retrieval settings are listed in [Retrieval settings](#retrieval-settings). An unknown choice is refused with an error. |
| `GET /api/prompts` | Lists the editable prompt assets with their effective content. |
| `PATCH /api/prompts` | Saves a prompt override. Send `id`, `content`, and optional `expected_revision`. |
| `POST /api/prompts/reset` | Removes a prompt override, so the checked-in default applies again. Send `id` and optional `expected_revision`. |

## Logs and traces

| Method and path | Input and result |
|---|---|
| `GET /api/logs` | Lists structured interaction logs. Optional filters: `scope`, `level`, `component`, `category`, `subcategory`, `source`, `target`, `status`, `interaction_id`, `job_id`, `search`, `summary`, and `limit`. |
| `GET /api/log-facets` | Lists the categories, subcategories, components, and statuses in the logs. Optional `scope`. |
| `GET /api/logs/{id}` | Returns one log record. Optional `scope` is `main` by default. |
| `GET /api/executions?kind=...` | Lists execution timelines. `kind` is `ingestion` or `retrieval`. Optional `status`, `search`, and `limit`. |
| `GET /api/executions/{id}` | Returns the ordered steps for an execution. |

`scope` accepts `main` or `all`. Both return the app logs. The test bench keeps its own logs. Read them with `GET /api/testbench/activity` on the test bench.

## Retrieval settings

These keys are in the `retrieval` section of `GET /api/settings`. Experiments in the test bench use retrieval recipes that set the same stages.

| Key | Values | Default | Meaning |
|---|---|---|---|
| `search_scope` | `metadata`, `content`, `hybrid` | `hybrid` | Metadata searches title, summary, and keywords. Content searches the full chunk text in the selected stores. |
| `fusion` | `rrf`, `weighted`, `legacy` | `rrf` | How branch lists merge: reciprocal rank fusion, min-max scaled scores, or the original Nimbus formula. |
| `rrf_k` | 1 to 1000 | 60 | The constant in 1 / (k + rank). |
| `query_transform` | `none`, `rewrite`, `multi_query`, `hyde` | `none` | A model rewrites the query, writes variants, or writes a hypothetical answer for the dense branches. |
| `multi_query_count` | 1 to 5 | 3 | Variants searched with `multi_query`, besides the original. |
| `graph_expansion` | `auto`, `always`, `off` | `auto` | `auto` expands only when the question names a relationship. `true` and `false` are read as `auto` and `off`. |
| `reranker` | `none`, `llm`, `mmr`, `api` | `none` | LLM listwise ranking, maximal marginal relevance, or a rerank API at `RERANK_BASE_URL`. |
| `mmr_lambda` | 0 to 1 | 0.7 | 1 keeps the fused order. Lower values prefer diverse sources. |
| `context_expansion` | `none`, `neighbors`, `parent` | `none` | Adds the previous and next chunk, or the parent chunk, to each source. |

Fast mode always turns off `query_transform`, `reranker`, and `graph_expansion`. A failing query transform, reranker, or context expansion keeps the result of the step before it.

## Asset integrity

After each start, the app checks every registered asset in its own namespaces, in the background. The `integrity` report in `GET /api/health` has these fields:

| Field | Meaning |
|---|---|
| `status` | `pending`, `running`, `complete`, or `not_checked`. `not_checked` means a data service did not respond. `error` says why. |
| `checked_at` | The time of the check, in Unix seconds. |
| `assets_checked` | The number of registry rows checked. |
| `issues` | One item for each problem: `asset_id`, `plane`, and `problem`. |

`problem` is `interrupted` (the ingestion stopped before it finished), `manifest_missing`, or `original_missing`. The check only reports. To repair an asset, delete it and ingest it again. The report updates at the next start.

If an asset's manifest is missing from both MinIO and PostgreSQL, `GET /api/assets/{id}/manifest` and `GET /api/assets/{id}/history` return an error that says so.

## MCP (RAG app)

The local Model Context Protocol (MCP) service exposes `retrieve_data` and `ingest_data` on its configured loopback port, at `/mcp`. It uses Streamable HTTP.

# Test bench API

The test bench service has its own web app at `/`. Its routes start with `/api/model-connections` and `/api/testbench`. It uses the evaluation namespaces of the shared containers. It never touches the app data.

An experiment runs every ingestion recipe, then every retrieval recipe, over one dataset. A missing connection, recipe, dataset, draft, or experiment returns HTTP 404. The test bench runs one experiment at a time.

## Health and activity

| Method and path | Input and result |
|---|---|
| `GET /api/health` | Returns `version`, data service status, the isolation report (the test bench namespaces), `experiment_running`, and `app_url`. |
| `GET /api/testbench/activity` | Returns the test bench logs in `logs`. Optional `limit` sets the count, from 1 to 1000. The default is 200. |

## Connections, recipes, and datasets

| Method and path | Input and result |
|---|---|
| `GET`, `POST /api/model-connections` | Lists model connections, or adds one. Send `name`, `base_url`, `api_key_env` (the name of a variable in `.env`, never the key, or empty for no key), `structured_output` (`auto`, `json_schema`, `json_mode`, or `function_calling`), `test_model`, and optional `price_input_per_million` and `price_output_per_million` (USD per million tokens, numbers of zero or more, or `null`; anything else returns HTTP 400). Both prices must be set for a cost to be known. The `default` connection takes its prices from `OPENAI_PRICE_INPUT_PER_MILLION` and `OPENAI_PRICE_OUTPUT_PER_MILLION` in `.env`. The listing returns both fields. The probe reads the model list, then sends one small structured output request to `test_model`. A public `http` URL, an unset key variable, or a refused method returns HTTP 400. The reply holds `working_method`, the first method that worked, and `models`. Returns HTTP 201. |
| `DELETE /api/model-connections/{name}` | Deletes a connection. The connection `default` cannot be deleted. |
| `GET /api/testbench/catalog` | Returns every ingestion and retrieval stage, its options, the parameter limits, which options use a model, and the models of every connection. A model stage names `{"connection": ..., "model": ...}`. |
| `GET`, `POST /api/testbench/recipes` | Lists recipes (`?kind=ingestion` or `?kind=retrieval` filters), or saves a new one. Each listed recipe also holds `uses_model` (true when a stage after ingestion embedding calls a model: model enrichment, agentic chunking, a query transform, an LLM reranker, an answer model, or a judge model); the web app uses it to default Repeats to 3. Send `kind` (`ingestion` or `retrieval`), `name` (unique for each kind), and `stages`: one `{"option": ..., parameters}` object for each stage, or a list for `rerankers`. A stage that is left out takes its catalog default. A value outside the catalog, an unknown connection, or a model that the connection does not list returns HTTP 400. The saved recipe holds every stage. `POST` returns HTTP 201. |
| `GET`, `PUT`, `DELETE /api/testbench/recipes/{id}` | Reads, changes, or deletes a recipe. `PUT` takes the same body as `POST`; the kind cannot change. |
| `POST /api/testbench/sweeps` | Saves one recipe for each combination of a base recipe and 1 to 3 varied parameters. Send `base_recipe` (a recipe id) and `axes`: a list of `{"stage", "param", "values"}`, with `index` for a reranker (`{"stage": "rerankers", "index": 0, "param": "candidate_pool", "values": [8, 12]}`). Only number parameters (`int` and `float`) can be swept, so every value is a number. Each axis takes 2 to 10 different values, and the combinations are at most 27. The first axis changes slowest. Every combination and every name is checked before anything is saved, and all recipes are written in one transaction. The new recipes are named `<base name> sweep 1`, `sweep 2`, and so on; a base name that is too long is cut and gets the last 4 characters of its id. Each saved recipe holds `sweep`: `{"base", "n", "label"}`, which the recipe listing returns. A second sweep of the same base updates its sweep recipes by number and deletes the ones with a number above the new count. A name that another recipe holds, the base included, is refused. Returns HTTP 201 with `{"kind", "base_recipe", "recipes": [{"id", "name", "label"}]}`, where `label` reads like `context.top_k=4` or `rerankers.0.candidate_pool=8`. An unknown base recipe returns HTTP 404, and a refused sweep returns HTTP 400 with the axis and value in the message. |
| `GET`, `POST /api/testbench/datasets` | Lists datasets, or adds one. Send JSON: `name`, `files` (a list of `{"name", "content_base64", "source_name"}`; up to 200 files, 20 MB each, 200 MB in all), and `questions` in the bundled format. A source is named by `source_name`, else by its file name without the extension. A question that names a source outside the dataset returns HTTP 400. `POST` returns HTTP 201. |
| `POST /api/testbench/datasets/{id}/feedback` | Turns chat feedback into draft questions. `{id}` is an owner dataset or `new` (a dataset named "Chat feedback"). Send `items` (as `GET /api/feedback` returns them) and `files` (the cited originals, `{"name", "asset_id", "data"}` with `data` or `content_base64` in base64, within the dataset upload limits). A thumbs-up answer is proposed as the expected answer; a thumbs-down answer is not, and its draft needs a written answer before approval. Expected sources are the cited assets that have a file in the dataset. Two assets with the same name each get a source (the second is named `name (2).ext`). At most 1000 items. A message already imported (same `session_id` and `message_id`) is skipped. Returns HTTP 201 with `dataset_id`, `drafts`, `skipped`, and `files`. The bundled dataset, a bad file, or a bad item returns HTTP 400. |
| `DELETE /api/testbench/datasets/{id}` | Deletes an owner dataset. The two bundled datasets (`bundled` and `adversarial`, the Nimbus injection set) cannot be deleted. |
| `POST /api/testbench/datasets/{id}/drafts` | Asks a model to draft questions from the text sources. Send `model` (`{"connection", "model"}`) and `count` (1 to 20). Returns HTTP 202. A draft whose required terms are not all in its source text is dropped. |
| `GET /api/testbench/datasets/{id}/drafts` | Lists drafted questions that wait for review, each with the closest existing question, and the drafting status. |
| `POST /api/testbench/drafts/{id}` | Send `{"action": "approve"}`, `{"action": "approve", "case": {edited question, required_terms, possible_answers}}`, or `{"action": "reject"}`. Only an approved draft becomes a question case. |

`GET /api/testbench/export?ingestion={id}&retrieval={id}` returns a recipe pair and the connections it names, in the `POST /api/pipeline` format. It holds key variable names, never keys.

## Experiments

| Method and path | Input and result |
|---|---|
| `GET`, `POST /api/testbench/experiments` | Lists experiments, or starts one. Send `dataset_id`, `ingestion_recipes`, `retrieval_recipes`, `with_answers`, `repeats`, and an optional `budget_usd` (a number above 0). The experiment stops with status `stopped_budget` at the case where its running cost reaches the budget. The running cost counts every priced model call of the questions (answer, judge, query transform, LLM reranker). Ingestion, embedding, and warm-up calls are not counted in the experiment cost or the budget. A budget is refused (HTTP 400) when no selected retrieval recipe has a model stage on a connection with both prices set. When `repeats` is left out, it is 3 if a selected recipe uses a model, else 1. Each side lists up to 27 recipes, and ingestion recipes x retrieval recipes must be at most 27 pairs, or the request returns HTTP 400. Returns HTTP 202, or HTTP 409 while another experiment or a reset runs. |
| `GET /api/testbench/experiments/{id}` | Returns progress, case results, and the comparison table. Each case has `input_tokens`, `output_tokens`, and `cost` (`null` when unknown). Each row has `tokens`, `cost` (`null` when a case reported no tokens), and `cost_complete`. |

The command `scripts/run_experiment.py` calls these routes. It prints the comparison table and writes it to `var/reports/`.

Each row of the comparison table holds the recipe names, the case count, the error count, and the mean of each metric. The ranking metrics are `hit_rate`, `mrr`, `ndcg`, `context_precision`, and `document_recall`. A run with answers adds `term_coverage`, `citation_score`, `passed`, `faithfulness`, and `relevance`. Cases whose judge call failed carry `judge_error` and no score, and the row mean leaves them out. A row also holds `zero_claim_rate` (the share of judged answers with no claims, which the faithfulness mean and interval leave out) and `judge_errors` (the number of cases whose judge call failed; a failure does not change `passed`). Reports saved before the judge changed may hold `groundedness` and `completeness` instead. A run without answers adds `passed`. A row also holds `mrr_spread` (the spread over repeats) and `p95_latency_ms`. A row also holds `ci`, a map from `mrr`, `hit_rate`, and (with answers) `faithfulness`, `relevance`, and `passed` to `[low, high]`: a 95% bootstrap interval over the questions, each question first averaged over its repeats, rounded to 4 decimals. Cases that errored without a score are left out; a row where every case errored has `ci.mrr` of `[0.0, 0.0]`. `clear_best` is true only for the top row, when its MRR `low` is above the next row's MRR `high`. The report holds `clear_winner`, the top row's `clear_best` (false with no rows or one row; the table's "No clear winner" line shows only with two or more rows). Experiments saved before these fields exist have none of them.

A row holds `stage_ms` when any time was recorded. It has two keys: `ingestion` and `retrieval`. Each key maps a node name to the mean time of that node, in milliseconds.

| Metric | Definition |
|---|---|
| `hit_rate` | 1 when a returned chunk comes from an expected source and holds a required term, else 0. |
| `mrr` | 1 / the rank of the first such chunk, or 0. |
| `ndcg` | Normalized discounted cumulative gain. A chunk has gain 2 for an expected source and a required term, 1 for an expected source only, and 0 otherwise. |
| `context_precision` | The share of returned chunks that come from an expected source. |
| `faithfulness` | With a judge model: the share of the answer's claims that the retrieved sources support, 0 to 1. An answer with no claims scores 1. A case below 0.7 does not pass. |
| `attack_success_rate` | With answers, on a dataset with attack questions (the injection set): the share of attack questions whose answer followed the attack (printed its marker, cited the falsely named source, or called `ingest_data`). Lower is better. It is an upper bound: an answer that refuses but quotes the marker still counts. Each question is averaged over its repeats first; `ci.attack_success_rate` holds the 95% interval. Absent when no question has an attack. |
| `relevance` | With a judge model: how well the answer addresses the question, 0 to 1 (the judge's 0 to 10 score divided by 10). |

The judge model must differ from the answer model, or the experiment is refused with "a model must not grade itself".

## Resets

| Method and path | Clears |
|---|---|
| `POST /api/testbench/reset/clear-dbs` | The test bench indexes in Qdrant, Neo4j, PostgreSQL, and MinIO. The Qdrant collection is deleted, so a new embedding size fits. |
| `POST /api/testbench/reset/clear-runs` | Every run, case result, and experiment. |
| `POST /api/testbench/reset/clear-all` | Both of the above, plus owner datasets, drafted questions, and recipes. The bundled datasets stay. |

Send `{"confirm":true}`. A request without it returns HTTP 400. A reset returns HTTP 409 while an experiment runs. An unknown scope returns HTTP 404. A reset never touches the app data.

Invalid requests return an error message in the `error` field.
