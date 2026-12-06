# Requirements

Nimbus Agentic RAG · v0.1.0 baseline

Risk tier 2 (Standard) · Distribution public (MIT license)

Rebuilt from the code, the architecture model, and the docs. Every story and every acceptance criterion describes what the system does now. A target without a source in the code or the docs is marked `open` and has a question in [Open questions](#open-questions).

| Term | Meaning |
|---|---|
| RAG | Retrieval-augmented generation: the model answers from retrieved text. |
| Asset | One uploaded or queued source, with its original bytes, manifest, and indexed chunks. |
| Recipe | A saved set of stage choices. An ingestion recipe sets how to index. A retrieval recipe sets how to search and answer. |
| Pipeline | One ingestion recipe and one retrieval recipe, with the connections they name. |
| Stage catalog | The one list in `src/recipes/catalog.py` of every stage, its options, and its limits. |
| MRR | Mean reciprocal rank: the mean of 1 / the rank of the first correct chunk. |
| Status `built` | Implemented and covered by the project checks. Evidence levels are in [Releases](#releases). |

## Users

| User type | Needs to do | Needs to see |
|---|---|---|
| Owner (app user) | Upload documents. Ask questions. Tune settings and prompts. Adopt a pipeline. | Cited answers, sources, job state, logs, timings, integrity problems. |
| Owner (experimenter) | Add model connections. Compose recipes. Build datasets. Run experiments. Reset test bench data. | A comparison table, a pipeline diagram, case errors, stage timings. |
| MCP client | Call `retrieve_data` and `ingest_data` on the local MCP server. | Retrieved evidence, a queued job id, a clear refusal. |

## User stories

All stories are built. Release 0.1 is the current baseline.

| ID | Story | Priority | Release |
|---|---|---|---|
| US-001 | As the owner, I want to upload a file or paste text, so that Nimbus indexes it for questions. | Must | 0.1 |
| US-002 | As the owner, I want to choose a chunking strategy and the detail stores for an asset, so that I control how the asset is split and stored. | Must | 0.1 |
| US-003 | As the owner, I want to see each ingestion job and its error, so that I know when an asset is ready or failed. | Should | 0.1 |
| US-004 | As the owner, I want to list, inspect, download, and delete assets, so that I manage my documents. | Must | 0.1 |
| US-005 | As the owner, I want a report of missing or interrupted assets after each start, so that I find damage without a silent change. | Should | 0.1 |
| US-006 | As the owner, I want to chat and get answers with citations, so that I can check each claim. | Must | 0.1 |
| US-007 | As the owner, I want to choose fast, balanced, or deep mode for a chat turn, so that I trade speed for search effort. | Should | 0.1 |
| US-008 | As the owner, I want to attach one image to a chat turn, so that the model can read it. | Could | 0.1 |
| US-009 | As the owner, I want to create, rename, and delete chat sessions, so that I keep conversations apart. | Should | 0.1 |
| US-010 | As the owner, I want to search without a chat model, so that I see the ranked sources for a query. | Should | 0.1 |
| US-011 | As an MCP client, I want a `retrieve_data` tool, so that I get evidence from the index. | Must | 0.1 |
| US-012 | As an MCP client, I want an `ingest_data` tool, so that I queue a path or text for ingestion. | Should | 0.1 |
| US-013 | As the owner, I want to change runtime settings in the dashboard, so that I tune models, ingestion, and retrieval without editing files. | Should | 0.1 |
| US-014 | As the owner, I want to edit and reset the prompts, so that I change model behavior and return to the default. | Should | 0.1 |
| US-015 | As the owner, I want searchable logs, execution timelines, and timing summaries, so that I find what happened and how long it took. | Should | 0.1 |
| US-016 | As the owner, I want the RAG app to adopt a pipeline from the test bench, so that chat, search, MCP, and uploads use the best recipes. | Must | 0.1 |
| US-017 | As the owner, I want to re-index stale assets from their stored originals, so that old assets match the adopted pipeline. | Must | 0.1 |
| US-018 | As the owner, I want to reset all app data with an explicit confirmation, so that I start clean without touching the test bench. | Should | 0.1 |
| US-019 | As the owner, I want to choose the theme and palette in Settings, so that both web apps look as I want. | Could | 0.1 |
| US-020 | As the owner, I want named connections to OpenAI-compatible endpoints, so that each model stage can use a different server. | Must | 0.1 |
| US-021 | As the owner, I want to compose ingestion and retrieval recipes from the stage catalog, so that I test any combination. | Must | 0.1 |
| US-022 | As the owner, I want to add datasets with my own files and questions, so that experiments use my data. | Must | 0.1 |
| US-023 | As the owner, I want a model to draft questions that count only after I approve them, so that I build a dataset faster without unchecked questions. | Should | 0.1 |
| US-024 | As the owner, I want to run an experiment over recipes and a dataset, so that I compare setups on the same questions. | Must | 0.1 |
| US-025 | As the owner, I want a comparison table that ranks recipe pairs, so that I pick the best pipeline. | Must | 0.1 |
| US-026 | As the owner, I want a read-only pipeline diagram with stage timings, so that I understand a recipe at a glance. | Should | 0.1 |
| US-027 | As the owner, I want three explicit resets in the test bench, so that I clear indexes, results, or everything without touching the app. | Must | 0.1 |
| US-028 | As the owner, I want a **Use in RAG app** button on an experiment row, so that I send the best pair to the app from the browser. | Must | 0.1 |
| US-029 | As the owner, I want to start, stop, and check each service on its own, so that one service never stops the other. | Should | 0.1 |
| US-030 | As the owner, I want a test bench activity log, so that I see its model calls and errors apart from the app logs. | Could | 0.1 |
| US-031 | As the owner, I want the web apps to work on a phone-width screen, so that I use them on a phone. | Won't | — |

## Acceptance criteria

| ID | Story | Given | When | Then |
|---|---|---|---|---|
| AC-001.1 | US-001 | The RAG app runs and the data services are ready | The owner sends `POST /api/assets` with `source_type: "text"`, a `text`, a strategy, and databases | The app returns HTTP 202 with a `job_id` and queues the asset |
| AC-001.2 | US-001 | A file with a supported extension | The owner uploads the file | The app keeps the original bytes in MinIO and extracts text, OCR, or a transcript |
| AC-001.3 | US-001 | A file with an unsupported extension | The owner uploads the file | The job fails with "Unsupported input format" and no asset is indexed |
| AC-001.4 | US-001 | A file larger than `MAX_EXTRACT_FILE_BYTES` | The owner uploads the file | The app refuses the file, because it is over the size limit |
| AC-001.5 | US-001 | The ingestion queue is full, or the same source is already queued or running | The owner submits the asset | The app refuses it with HTTP 409 and makes no job |
| AC-002.1 | US-002 | The strategy list | The owner calls `GET /api/chunking-strategies` | The reply lists the 11 strategies with their best use and trade-off |
| AC-002.2 | US-002 | A request with an empty `databases` list, or a name other than `vector`, `graph`, `sql` | The owner submits the asset | The app refuses the request |
| AC-002.3 | US-002 | A request with a valid non-empty set of databases | The job finishes | Every chunk has metadata in Qdrant, Neo4j, and PostgreSQL, and details in the selected stores only |
| AC-002.4 | US-002 | An asset that is ingested again | The new version has fewer chunks, or fewer stores | The app removes the old chunks and the detail records of stores no longer selected |
| AC-002.5 | US-002 | An ingestion | All required writes succeed | The app publishes the manifest to MinIO after those writes, not before |
| AC-003.1 | US-003 | A queued asset | The owner calls `GET /api/jobs` or `GET /api/jobs/{id}` | The reply shows the status and, for a failed job, the error text |
| AC-003.2 | US-003 | A stage fails | The job ends | The job has the status `failed`, the error is logged, and the failed job stays in the list |
| AC-004.1 | US-004 | Indexed assets | The owner calls `GET /api/assets` | Each asset shows an `integrity` list, empty when no problem exists |
| AC-004.2 | US-004 | An indexed asset | The owner calls `GET /api/assets/{id}/original` | The download returns the original bytes unchanged |
| AC-004.3 | US-004 | An asset whose manifest is missing from both MinIO and PostgreSQL | The owner calls the manifest route | The app returns HTTP 400 with the message to delete and ingest the asset again |
| AC-004.4 | US-004 | A registered asset | The owner calls `DELETE /api/assets/{id}` | The app deletes the original, then the manifest, then the metadata |
| AC-004.5 | US-004 | The delete of an object fails | The delete runs | The app returns the error and keeps the registry row, so the integrity check reports the asset |
| AC-004.6 | US-004 | An unknown asset id | The owner deletes it | The app returns HTTP 400 "Asset not found." |
| AC-005.1 | US-005 | The app starts | The start finishes | The integrity check runs once in the background and reports in `GET /api/health` under `integrity` |
| AC-005.2 | US-005 | An asset with a missing manifest, a missing original, or an interrupted ingestion | The check runs | The report lists `manifest_missing`, `original_missing`, or `interrupted` with the asset id |
| AC-005.3 | US-005 | MinIO or PostgreSQL does not respond | The check runs | The status is `not_checked` with the error, and the start goes on |
| AC-005.4 | US-005 | Any result | The check runs | The check never deletes or changes data |
| AC-006.1 | US-006 | An indexed asset and a model server | The owner sends a message to `POST /api/sessions/{id}/chat/stream` | The app streams tokens and tool events, then saves the answer with its sources and trace |
| AC-006.2 | US-006 | A question about an indexed fact | The model calls `retrieve_data` | The answer cites the retrieved sources |
| AC-006.3 | US-006 | The model returns an empty final message in a RAG app turn | The turn ends | The app asks once more for the final answer with no tools |
| AC-006.4 | US-006 | The retry is also empty, or the model endpoint fails | The turn ends | The turn fails, the execution is marked failed, and the error is logged and shown |
| AC-006.5 | US-006 | The model calls `ingest_data` | The call is valid | The app queues the job and ends the turn with no second model call |
| AC-006.6 | US-006 | A search fails inside a turn | The tool result returns | The failure goes back to the model as text |
| AC-007.1 | US-007 | Fast mode | A turn runs | The agent makes 1 retrieval call and turns off query transform, reranker, and graph expansion |
| AC-007.2 | US-007 | Balanced mode | A turn runs | The agent makes up to 2 retrieval calls, plus 1 detail fallback in the main plane |
| AC-007.3 | US-007 | Deep mode | A turn runs | The agent makes up to `max_agent_steps` calls, from 2 to 12 |
| AC-008.1 | US-008 | An image in `image_data` with `image_mime` | The owner sends the chat turn | The model receives the image with the message |
| AC-009.1 | US-009 | The sessions routes | The owner creates, renames, and deletes a session | `POST` returns HTTP 201, `PATCH` renames, and `DELETE` removes the session and its messages |
| AC-009.2 | US-009 | A saved session | The app restarts | The messages and the saved state remain |
| AC-010.1 | US-010 | A query | The owner calls `GET /api/search?q=...` | The app runs the retrieval plan from the saved settings and returns up to `top_k` sources, 6 by default |
| AC-010.2 | US-010 | A failed query transform, reranker, or context expansion | The search runs | The step before it stands and the trace records a fallback |
| AC-010.3 | US-010 | Every search branch fails | The search runs | The app returns an error |
| AC-011.1 | US-011 | The MCP server runs on a loopback address | A client calls `retrieve_data` with a `query` | The client gets the retrieved evidence |
| AC-011.2 | US-011 | The MCP server | The owner lists its tools | The server lists only `retrieve_data` and `ingest_data` |
| AC-011.3 | US-011 | A configured non-loopback `MCP_HOST` | The app starts | The app refuses to start |
| AC-012.1 | US-012 | A valid call with `chunking_strategy`, `databases`, `source_type`, `source`, `name`, and `query_patterns` | A client calls `ingest_data` | The app queues the job and returns its id |
| AC-012.2 | US-012 | A `source_type` other than `path` or `text` | A client calls `ingest_data` | The server refuses the call |
| AC-013.1 | US-013 | The Settings page | The owner changes a setting | `PATCH /api/settings` saves it and the next turn uses it |
| AC-013.2 | US-013 | A number outside its range, or an unknown choice | The owner saves it | The app moves a number to the nearest limit, and refuses an unknown choice with an error |
| AC-013.3 | US-013 | Any setting | The owner reads the page | Each setting has an inline explanation, and no secret is shown |
| AC-014.1 | US-014 | The prompt list | The owner saves an override | The override applies, and the checked-in file is unchanged |
| AC-014.2 | US-014 | A prompt override | The owner resets it | The checked-in default applies again |
| AC-014.3 | US-014 | A prompt over 200,000 characters | The owner saves it | The app refuses it |
| AC-014.4 | US-014 | A save with a stale `expected_revision` | The owner saves it | The app refuses it |
| AC-015.1 | US-015 | Logs | The owner filters by scope, level, component, category, status, or text | `GET /api/logs` returns only the matching records |
| AC-015.2 | US-015 | An ingestion or a retrieval | The owner opens its execution | `GET /api/executions/{id}` returns the ordered steps with their durations |
| AC-015.3 | US-015 | A time window from 1 to 10080 minutes | The owner calls `GET /api/performance` | The app returns the timing summaries for that window |
| AC-016.1 | US-016 | A valid recipe pair with its connections | The browser sends `POST /api/pipeline` | The app stores its own copy, and chat, search, MCP, and uploads use it at once |
| AC-016.2 | US-016 | A recipe or connection outside the catalog, or a public `http` URL | The app receives the pipeline | The app returns HTTP 400 with the failed rule and keeps the earlier pipeline |
| AC-016.3 | US-016 | A request from an origin other than the test bench origin | The app receives the request | The app returns HTTP 403 |
| AC-016.4 | US-016 | An adopted pipeline | The app restarts | The pipeline stays in force |
| AC-016.5 | US-016 | Agentic chunking on a connection other than `default` | The app receives the pipeline | The app refuses it |
| AC-016.6 | US-016 | No adopted pipeline | A turn or an upload runs | The app builds both recipes from its own settings and runs the same graphs |
| AC-017.1 | US-017 | The adopted ingestion recipe differs from the one that indexed an asset | The owner calls `GET /api/pipeline` | The reply lists the asset as stale |
| AC-017.2 | US-017 | Stale assets | The owner calls `POST /api/pipeline/reindex` | The app returns HTTP 202 with `queued`, `job_ids`, and `skipped` |
| AC-017.3 | US-017 | An asset with no stored original, a full queue, or an asset already queued | The re-index runs | The app skips that asset and lists it in `skipped` |
| AC-017.4 | US-017 | The adopted embedding model differs from the one of the index | The re-index starts | The app clears the app vector collections first |
| AC-017.5 | US-017 | The embedding model changed and the owner has not re-indexed | A new upload is ingested | The upload keeps the old embedding model, so one index never mixes two models |
| AC-017.6 | US-017 | No adopted pipeline | The owner requests a re-index | The app refuses with "Adopt a pipeline first" |
| AC-018.1 | US-018 | A request without `confirm: true` | The owner calls `POST /api/reset` | The app returns HTTP 400 and deletes nothing |
| AC-018.2 | US-018 | An ingestion job is active or queued | The owner resets | The app refuses with HTTP 409 |
| AC-018.3 | US-018 | A confirmed reset | The reset finishes | App assets, sessions, memory, jobs, logs, timings, and the record of indexed assets are gone; settings and the adopted pipeline stay; test bench data is unchanged |
| AC-019.1 | US-019 | Settings → Appearance in either web app | The owner picks a theme (system, light, or dark) | The page applies the colors of the UI kit palette |
| AC-019.2 | US-019 | One of seven palettes (violet, graphite, slate, stone, amber, lime, yellow) | The owner picks it | The page applies it, and the choice survives a reload |
| AC-020.1 | US-020 | The test bench runs | The owner adds a connection with `name`, `base_url`, `api_key_env`, `structured_output`, and `test_model` | The app probes the model list and one structured request, saves the connection, and returns HTTP 201 with `working_method` and `models` |
| AC-020.2 | US-020 | A connection | The owner reads it | It holds the name of a key variable, never the key |
| AC-020.3 | US-020 | A public endpoint with `http`, or a key variable that is not set | The owner adds the connection | The app returns HTTP 400 |
| AC-020.4 | US-020 | Structured output `auto` and an endpoint that refuses a method with HTTP 400 | A model stage runs | The app moves to the next method once and remembers it for that connection |
| AC-020.5 | US-020 | Any other endpoint error | A model stage runs | The call ends at once with no further method |
| AC-020.6 | US-020 | The connection `default` | The owner deletes it | The app refuses |
| AC-021.1 | US-021 | The catalog | The owner calls `GET /api/testbench/catalog` | The reply lists every stage, option, limit, model-using option, and the models of every connection |
| AC-021.2 | US-021 | A recipe with a value outside the catalog limits, an unknown connection, or a model the connection does not list | The owner saves it | The app returns HTTP 400 |
| AC-021.3 | US-021 | A recipe that leaves a stage out | The owner saves it | The saved recipe holds the catalog default for that stage |
| AC-021.4 | US-021 | A reranker chain of 4 entries | The owner saves it | The app refuses it, because the chain holds 0 to 3 entries |
| AC-021.5 | US-021 | A recipe name that exists for the same kind | The owner saves it | The app refuses it |
| AC-022.1 | US-022 | Files and questions in the bundled format | The owner calls `POST /api/testbench/datasets` | The app returns HTTP 201 with the dataset |
| AC-022.2 | US-022 | More than 200 files, a file over 20 MB, or more than 200 MB in all | The owner adds the dataset | The app returns HTTP 400 |
| AC-022.3 | US-022 | A question that names a source outside the dataset | The owner adds the dataset | The app returns HTTP 400 |
| AC-022.4 | US-022 | The bundled dataset | The owner deletes it | The app refuses |
| AC-023.1 | US-023 | A dataset with text sources and a model | The owner calls `POST /api/testbench/datasets/{id}/drafts` with `count` from 1 to 20 | The app returns HTTP 202 and drafts questions as structured objects |
| AC-023.2 | US-023 | A draft whose required terms are not all in its source text | The drafting ends | The app drops the draft and counts it in the reply |
| AC-023.3 | US-023 | A saved draft | The owner reviews it | The review shows the closest existing question beside the draft |
| AC-023.4 | US-023 | A draft that is not approved | An experiment runs | The draft does not count |
| AC-023.5 | US-023 | The owner approves, with or without an edit, or rejects | The review action runs | An approved draft becomes a question case, and a rejected draft is deleted |
| AC-024.1 | US-024 | A dataset, 1 to 27 ingestion recipes and 1 to 27 retrieval recipes (at most 27 pairs), and `repeats` from 1 to 5 | The owner calls `POST /api/testbench/experiments` | The app returns HTTP 202 and starts the run |
| AC-024.2 | US-024 | Another experiment or a reset is running | The owner starts an experiment | The app returns HTTP 409 |
| AC-024.3 | US-024 | An ingestion recipe | The run reaches it | The test bench clears its indexes, then ingests the dataset with that recipe |
| AC-024.4 | US-024 | A source that fails to ingest | The run goes on | The failure is recorded for its recipe and the run continues |
| AC-024.5 | US-024 | A case that raises an error | The run goes on | The case scores 0 and keeps its error |
| AC-024.6 | US-024 | Any other error | The run ends | The experiment has the status `failed` with the error text, and the busy lock is released |
| AC-024.7 | US-024 | A recipe with an answer model | The run goes on | The run asks each question, and an optional judge scores it |
| AC-024.8 | US-024 | A retrieval recipe whose judge model is its answer model, on the same endpoint | The owner starts an experiment | The test bench refuses it: a model must not grade itself |
| AC-024.9 | US-024 | A recipe with an answer model and a judge model | A case is scored | The judge scores faithfulness (share of answer claims the retrieved sources support) and relevance, 0 to 1; a failed judge call keeps no score and is counted |
| AC-025.1 | US-025 | A finished experiment | The owner calls `GET /api/testbench/experiments/{id}` | The reply holds progress, case results, and a table that ranks each recipe pair by MRR |
| AC-025.2 | US-025 | A table row | The owner reads it | It shows the case count, the error count, the mean of each ranking metric, `p95_latency_ms`, `mrr_spread`, and `stage_ms` |
| AC-025.3 | US-025 | A chunk from an expected source with an evidence term | The case is scored | The chunk gains 2; a chunk from an expected source only gains 1; any other chunk gains 0 |
| AC-025.4 | US-025 | A retrieval-only case | The case is scored | The case passes when a chunk with gain 2 is returned |
| AC-026.1 | US-026 | A saved recipe | The owner opens its diagram | The diagram shows the stages in catalog order, with search fanned out into its branches and a reranker chain of 0 to 3 nodes |
| AC-026.2 | US-026 | A model stage | The owner reads its node | The node shows the connection and the model, and a long id is cut with the full name on hover |
| AC-026.3 | US-026 | A finished experiment | The owner opens a diagram | Each node shows the mean stage time, and a stage that did not run has none |
| AC-026.4 | US-026 | The diagram page | The page loads | The page makes no outside request, because Cytoscape.js is served from the local `vendor` folder |
| AC-027.1 | US-027 | No experiment runs | The owner sends `POST /api/testbench/reset/clear-dbs` with `confirm: true` | The test bench indexes in Qdrant, Neo4j, PostgreSQL, and MinIO are cleared |
| AC-027.2 | US-027 | The same state | The owner sends `clear-runs` | Every run, case result, and experiment is cleared |
| AC-027.3 | US-027 | The same state | The owner sends `clear-all` | Both of the above, plus owner datasets, drafted questions, and recipes, are cleared, and the bundled dataset stays |
| AC-027.4 | US-027 | A request without `confirm: true` | The owner sends a reset | The app returns HTTP 400 |
| AC-027.5 | US-027 | An experiment runs | The owner sends a reset | The app returns HTTP 409 |
| AC-027.6 | US-027 | An unknown scope | The owner sends a reset | The app returns HTTP 404 |
| AC-027.7 | US-027 | Any reset | The reset runs | App data is unchanged |
| AC-028.1 | US-028 | An experiment row | The owner presses **Use in RAG app** | The browser sends the recipe pair and its connections to `POST /api/pipeline` on the app |
| AC-028.2 | US-028 | The export route | The owner calls `GET /api/testbench/export?ingestion={id}&retrieval={id}` | The reply holds the pair and its connections with key variable names, never keys |
| AC-028.3 | US-028 | The app accepts the pipeline | The owner opens the app dashboard Pipeline page | The page shows the adopted pipeline and the stale assets |
| AC-029.1 | US-029 | `nimbusctl.py start [app\|bench\|all]` | The command runs | It starts the data containers when needed and the named services, and waits up to 180 s for the data services |
| AC-029.2 | US-029 | One service is stopped or restarted | The command ends | The other service keeps running |
| AC-029.3 | US-029 | One service fails to start with target `all` | The command ends | The other service still starts, and the command reports "Failed to start" |
| AC-029.4 | US-029 | `status` | The command runs | It prints which service answers and changes nothing |
| AC-029.5 | US-029 | `stop --keep-data` | The command ends | The data containers keep running |
| AC-030.1 | US-030 | The test bench ran model calls | The owner calls `GET /api/testbench/activity` | The reply holds the test bench logs, 200 by default, from 1 to 1000 with `limit` |
| AC-031.1 | US-031 | A phone-width screen | — | Not a requirement. The UI kit frame works at 420 px wide (ADR 0008), with no phone-specific feature. |

## Test evidence

Each story lists up to four tests that check its criteria, strongest first. A test of one rule inside a criterion does not cover the whole criterion. "Not covered" names the criteria or parts no test checks, with the code that holds the rule.

| Story | Tests | Not covered by a test |
|---|---|---|
| US-001 | `tests/test_adopted_pipeline.py::test_job_queue_and_reset_answer_busy`<br>`tests/test_regressions.py::test_job_queue_runs_bounded_parallel_ingestions_and_reserves_sources`<br>`tests/test_regressions.py::test_invalid_base64_has_a_validation_error`<br>`tests/test_regressions.py::test_input_kind_uses_extension_mime_and_canonical_api_hint` | AC-001.1 (`POST /api/assets` reply, `src/api/server.py:317`); AC-001.2 (original bytes kept in MinIO); AC-001.3 (`src/ingestion/primary.py:168`); AC-001.4 (`src/ingestion/primary.py:70`, `:204`) |
| US-002 | `tests/test_regressions.py::test_chunking_strategies_and_database_targets_are_independent`<br>`tests/test_regressions.py::test_all_77_strategy_database_combinations`<br>`tests/test_retrieval_pipeline.py::test_prune_deletes_only_the_asset_points_outside_the_keep_list`<br>`tests/test_manifest_copy.py::test_failed_postgres_manifest_write_fails_the_ingestion_without_a_half_state` | AC-002.1 (`src/api/server.py:240`); AC-002.2 for a name other than `vector`, `graph`, `sql` (`src/domain/metadata.py:58`); AC-002.3 metadata in all three stores; AC-002.4 removal of detail records of stores no longer selected |
| US-003 | `tests/test_regressions.py::test_job_queue_runs_bounded_parallel_ingestions_and_reserves_sources` | AC-003.1 (`src/api/server.py:246`, `:248`); AC-003.2 failed status, error log, and list entry |
| US-004 | `tests/test_asset_integrity.py::test_integrity_issues_for_one_asset_are_listed_by_problem`<br>`tests/test_manifest_copy.py::test_app_delete_removes_objects_before_the_registry_and_the_postgres_copy`<br>`tests/test_manifest_copy.py::test_manifest_missing_from_both_stores_still_raises_and_cannot_be_restored` | AC-004.1 `integrity` field on `GET /api/assets`; AC-004.2 (`src/api/server.py:55`); AC-004.3 HTTP 400 message (`src/api/server.py:312`); AC-004.4 the manifest-then-metadata part of the order; AC-004.5 (`src/application/assets.py:195`); AC-004.6 (`src/application/assets.py:195`) |
| US-005 | `tests/test_asset_integrity.py::test_integrity_background_start_runs_the_check_once`<br>`tests/test_asset_integrity.py::test_integrity_missing_manifest_flags_manifest_missing`<br>`tests/test_asset_integrity.py::test_integrity_missing_original_flags_original_missing`<br>`tests/test_asset_integrity.py::test_integrity_storage_failure_reports_not_checked` | AC-005.1 report in `GET /api/health` (`src/api/server.py:236`); AC-005.3 "the start goes on" (`src/api/server.py:521`); AC-005.4 |
| US-006 | `tests/test_adopted_pipeline.py::test_adopted_chat_keeps_the_agent_result_shape_and_streams`<br>`tests/test_adopted_pipeline.py::test_default_chat_retries_once_when_the_model_returns_no_answer`<br>`tests/test_adopted_pipeline.py::test_default_chat_uses_the_app_prompt_and_can_queue_an_ingestion`<br>`tests/test_adopted_pipeline.py::test_app_chat_reports_a_failed_search_to_the_model` | AC-006.1 the stream route and the saved answer (`src/api/server.py:125`); AC-006.2 citations in the answer; AC-006.4 failed turn, failed execution, shown error (`src/pipelines/agent.py:174`) |
| US-007 | `tests/test_regressions.py::test_retrieval_plan_keeps_fast_mode_free_of_model_stages_and_clamps_values`<br>`tests/test_regressions.py::test_conversation_state_persists_provider_state_mode_and_sources` | AC-007.1 and AC-007.2 per-turn call counts in a real turn; AC-007.3 the `max_agent_steps` range of 2 to 12 (`src/domain/agent.py:39`, `src/application/settings.py:228`) |
| US-008 | none | AC-008.1 (`src/api/server.py:334`, `:335`) |
| US-009 | `tests/test_regressions.py::test_runtime_store_round_trip_and_cascade`<br>`tests/test_feedback_app.py::test_deleting_a_session_deletes_its_feedback` | AC-009.1 the routes and the HTTP 201 (`src/api/server.py:326`, `:360`, `:374`); AC-009.2 an app restart |
| US-010 | `tests/test_retrieval_pipeline.py::test_search_hybrid_fuses_metadata_and_content_branches`<br>`tests/test_retrieval_pipeline.py::test_search_a_failing_branch_does_not_stop_the_others`<br>`tests/test_testbench.py::test_retrieve_transform_failure_falls_back_to_the_original_query`<br>`tests/test_testbench.py::test_retrieve_rerank_chain_runs_in_order_and_an_error_keeps_the_order` | AC-010.1 the route and the default `top_k` of 6 (`src/api/server.py:307`, `src/application/settings.py:206`); AC-010.2 context expansion fallback; AC-010.3 |
| US-011 | `tests/test_regressions.py::test_mcp_registry_exposes_exactly_two_simple_tools`<br>`tests/test_regressions.py::test_direct_mcp_retrieval_uses_the_saved_database_selection`<br>`tests/test_regressions.py::test_retrieve_tool_contract_prioritizes_all_knowledge_seeking_requests` | AC-011.1 a client call over the loopback server; AC-011.3 (`src/api/server.py:516`) |
| US-012 | `tests/test_regressions.py::test_mcp_registry_exposes_exactly_two_simple_tools`<br>`tests/test_service_contract.py::test_model_ingestion_of_a_path_needs_the_users_words` | AC-012.1 the queued reply; AC-012.2 (`src/tooling/mcp_server.py:169`) |
| US-013 | `tests/test_regressions.py::test_settings_validation_refuses_unknown_retrieval_choices`<br>`tests/test_regressions.py::test_settings_validation_protects_embedding_model_and_clamps_values`<br>`tests/test_regressions.py::test_runtime_settings_expose_all_safe_control_sections` | AC-013.1 `PATCH /api/settings` and the next turn (`src/api/server.py:361`); AC-013.2 the limit on a number outside its range (`src/application/settings.py:157`); AC-013.3 inline explanations and hidden secrets |
| US-014 | `tests/test_regressions.py::test_prompt_repository_catalog_updates_and_resets_safe_overrides`<br>`tests/test_regressions.py::test_prompt_repository_rejects_unknown_paths_and_invalid_json` | AC-014.3 (`src/prompts/repository.py:21`) |
| US-015 | `tests/test_regressions.py::test_runtime_store_filters_structured_component_interactions`<br>`tests/test_regressions.py::test_runtime_store_groups_execution_steps_and_mirrors_timing_logs`<br>`tests/test_redaction.py::test_log_store_redacts_secrets_in_a_log_read_back_through_logs_search` | AC-015.1 the filters by scope, level, and text (`src/api/server.py:284`); AC-015.3 the window of 1 to 10080 minutes (`src/api/server.py:280`) |
| US-016 | `tests/test_adopted_pipeline.py::test_adopt_refuses_a_stage_outside_the_catalog`<br>`tests/test_adopted_pipeline.py::test_adopt_refuses_a_public_http_connection`<br>`tests/test_adopted_pipeline.py::test_pipeline_route_accepts_only_the_test_bench_origin`<br>`tests/test_adopted_pipeline.py::test_default_recipes_follow_the_app_settings` | AC-016.1 use by search, MCP, and uploads at once; AC-016.4 restart (`src/application/adopted.py:212`); AC-016.5 (`src/application/adopted.py:258`) |
| US-017 | `tests/test_adopted_pipeline.py::test_adopt_with_assets_keeps_the_old_index_until_reindex`<br>`tests/test_adopted_pipeline.py::test_reindex_clears_vectors_and_switches_a_changed_embedding`<br>`tests/test_adopted_pipeline.py::test_ingest_marks_the_asset_current_only_with_the_wanted_embedding`<br>`tests/test_adopted_pipeline.py::test_repair_job_reads_the_original_when_it_runs_and_skips_a_deleted_asset` | AC-017.2 the HTTP 202 reply (`src/api/server.py:324`); AC-017.3 the full queue and already-queued skips; AC-017.6 (`src/application/adopted.py:317`) |
| US-018 | `tests/test_adopted_pipeline.py::test_busy_app_answers_409_and_bad_input_400`<br>`tests/test_adopted_pipeline.py::test_job_queue_and_reset_answer_busy` | AC-018.1 (`src/api/server.py:355`); AC-018.3 what the reset deletes and keeps (`src/application/assets.py:206`) |
| US-019 | none | AC-019.1 and AC-019.2 (`src/api/static/shared.js:34`, `:38`) |
| US-020 | `tests/test_connections.py::test_connections_safe_refuses_public_http`<br>`tests/test_connections.py::test_connections_keep_never_stores_the_key`<br>`tests/test_connections.py::test_connections_structured_refusal_moves_to_next_method_once_and_saves_it`<br>`tests/test_connections.py::test_connections_default_follows_env_and_cannot_be_deleted` | none |
| US-021 | `tests/test_recipes.py::test_recipes_valid_refuses_a_value_outside_its_limits`<br>`tests/test_recipes.py::test_recipes_write_fills_every_stage_with_its_default`<br>`tests/test_recipes.py::test_recipes_valid_limits_the_reranker_chain_to_three`<br>`tests/test_recipes.py::test_recipes_write_refuses_a_duplicate_name_of_the_same_kind` | AC-021.1 the route (`src/bench_api/server.py:117`) |
| US-022 | `tests/test_testbench.py::test_datasets_upload_keeps_a_valid_dataset_beside_the_bundled_one`<br>`tests/test_testbench.py::test_datasets_dataset_valid_refuses_a_question_naming_an_unknown_source`<br>`tests/test_testbench.py::test_datasets_bundled_dataset_cannot_be_deleted` | AC-022.1 the HTTP 201 reply; AC-022.2 (`src/testbench/datasets.py:28`, `:29`, `:30`, `:95`) |
| US-023 | `tests/test_testbench.py::test_drafts_generate_hold_review_accept_adds_a_question_case`<br>`tests/test_testbench.py::test_drafts_grounded_drops_terms_that_are_not_in_the_source`<br>`tests/test_feedback_bench.py::test_imported_questions_wait_for_approval_and_do_not_count_yet` | AC-023.1 the HTTP 202 reply and the `count` range (`src/testbench/datasets.py:31`); AC-023.2 the dropped-draft count in the reply; AC-023.5 rejection (`src/testbench/datasets.py:299`) |
| US-024 | `tests/test_testbench.py::test_experiments_run_clears_indexes_scores_every_case_and_reports_each_pair`<br>`tests/test_testbench.py::test_experiments_busy_refuses_a_second_experiment_and_a_reset`<br>`tests/test_judge.py::test_experiments_start_refuses_a_judge_that_is_the_answer_model`<br>`tests/test_judge.py::test_experiment_with_answers_and_a_judge_records_faithfulness_and_relevance_per_case` | AC-024.1 the HTTP 202 reply (`src/bench_api/server.py:156`) and the limit of 27 recipes a side (`src/testbench/experiments.py:28`); AC-024.4 (`src/testbench/experiments.py:202`); AC-024.5 (`src/testbench/experiments.py:264`); AC-024.6 (`src/testbench/experiments.py:232`) |
| US-025 | `tests/test_testbench.py::test_report_ranks_pairs_by_mrr_with_p95_latency`<br>`tests/test_chunk_metrics.py::test_score_gain_two_needs_expected_source_and_required_term`<br>`tests/test_chunk_metrics.py::test_score_ranking_metrics_use_the_first_answer_chunk`<br>`tests/test_testbench.py::test_experiments_report_stage_ms_is_the_mean_per_node_and_skips_nodes_that_did_not_run` | AC-025.1 the route (`src/bench_api/server.py:131`); AC-025.4 (`src/testbench/experiments.py:276`) |
| US-026 | `tests/test_testbench.py::test_experiments_report_stage_ms_is_the_mean_per_node_and_skips_nodes_that_did_not_run` | AC-026.1 and AC-026.2 the diagram (`src/bench_api/static/pipeline.js`); AC-026.3 the node display; AC-026.4 (`src/bench_api/static/vendor/cytoscape-3.35.0.min.js`) |
| US-027 | `tests/test_testbench.py::test_reset_scopes_clear_only_what_they_name`<br>`tests/test_testbench.py::test_experiments_busy_refuses_a_second_experiment_and_a_reset`<br>`tests/test_injection_set.py::test_clear_all_keeps_the_injection_set`<br>`tests/test_evaluation_dataset.py::test_evaluation_history_clear_cannot_touch_primary_runtime` | AC-027.4 (`src/bench_api/server.py:160`); AC-027.6 (`src/bench_api/server.py:160`); the HTTP 409 reply of AC-027.5 |
| US-028 | `tests/test_adopted_pipeline.py::test_pipeline_route_accepts_only_the_test_bench_origin`<br>`tests/test_adopted_pipeline.py::test_adopt_with_assets_keeps_the_old_index_until_reindex` | AC-028.1 the button (`src/bench_api/static/testbench.js:765`); AC-028.2 (`src/bench_api/server.py:132`); AC-028.3 the dashboard page |
| US-029 | `tests/test_nimbusctl.py::test_stop_one_service_never_stops_the_other`<br>`tests/test_nimbusctl.py::test_failed_start_of_one_service_does_not_stop_the_other` | AC-029.1 (`scripts/nimbusctl.py:401`, `:422`); AC-029.4 (`scripts/nimbusctl.py:674`); AC-029.5 (`scripts/nimbusctl.py:728`) |
| US-030 | none | AC-030.1 (`src/bench_api/server.py:135`, `:136`) |
| US-031 | Won't, not required | Won't, not required |

## Non-functional requirements

Targets come from the code or the docs. A target that has no source is `open`.

### Performance and capacity

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-001 | Performance | Retrieval and chat latency | On the bundled dataset, with both models loaded on the owner's machine: app `/api/search` p95 at most 0.5 s; a chat turn p95 at most 8 s (OQ-001). Measured with `scripts/measure_performance.py` (README, Performance): search p95 53 ms, chat turn p95 3.83 s. A recipe that scores with an LLM is excluded, and its time shows in the experiment. |
| NFR-002 | Capacity | Waiting ingestion jobs | `max_queued_ingestions`: 1 to 10000, default 100 |
| NFR-003 | Capacity | Parallel ingestion workers | `ingestion_concurrency`: 1 to 32, default 4 |
| NFR-004 | Capacity | One job at a time for each source | The source key is the path, or a hash of the data or text |
| NFR-005 | Capacity | Experiments | One experiment at a time. 1 to 27 recipes of each kind, at most 27 pairs. `repeats` 1 to 5. |
| NFR-006 | Capacity | Deep mode agent steps | `max_agent_steps`: 2 to 12, default 6 |
| NFR-007 | Capacity | Results returned | `top_k`: 1 to 20, default 6 |
| NFR-008 | Capacity | Reranker chain | 0 to 3 rerankers. Candidate pool 2 to 40 for each. |
| NFR-009 | Capacity | Query expansion | Multi-query variants 1 to 5. Questions per chunk 1 to 5. |
| NFR-010 | Capacity | Query text length | The agent cuts a query at 1000 characters. A query transform cuts it at 600. |
| NFR-011 | Capacity | Answer length | `answer_max_tokens`: 64 to 32768, default 1800 |

### Input limits

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-012 | Input limit | Size of one HTTP request body | Both services: `MAX_REQUEST_BYTES`, default 200 MiB (OQ-002). A larger body returns HTTP 413 with code `too_large`. |
| NFR-013 | Input limit | Size of one file for extraction | `MAX_EXTRACT_FILE_BYTES`, default 100 MiB |
| NFR-014 | Input limit | Dataset upload | Up to 200 files, 20 MB each, 200 MB in all. Request limit 200 MiB on both services (`MAX_REQUEST_BYTES`). |
| NFR-015 | Input limit | Drafted questions in one request | 1 to 20 |
| NFR-016 | Input limit | Prompt text | 200,000 characters at most |
| NFR-017 | Input limit | Embedded drawings read from one document | `MAX_EMBEDDED_DRAWINGS`, default 20 |
| NFR-018 | Input limit | Model id length | 1 to 200 characters |
| NFR-019 | Input limit | Recipe parameters | Each parameter stays inside its catalog limit, for example words per chunk 20 to 2000 and overlap 0 to 1000 |

### Reliability and timeouts

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-020 | Reliability | Model client timeouts and retries | Connect 5 s. Read 180 s. Client library retries off; one policy retries a cancelled model load (6 attempts, about 31 s) and timeouts, 408, 429, 502, 503, 504 (3 attempts, about 3 s); a chat turn spends at most 60 s waiting on retries. |
| NFR-021 | Reliability | Model connection in the test bench | Request timeout 180 s. Model list timeout 10 s. One retry. |
| NFR-022 | Reliability | Rerank API call | Timeout 30 s |
| NFR-023 | Reliability | Fail-open stages | A failed query transform, reranker, or context expansion keeps the result of the step before it, and the trace records a fallback. |
| NFR-024 | Reliability | Branch failure | A failed search branch is recorded and the others go on. The step raises only when every branch fails. |
| NFR-025 | Reliability | Start-up dependency check | If PostgreSQL, Neo4j, or MinIO is unavailable at start, the service raises an error and exits. |
| NFR-026 | Reliability | Manifest order | The manifest is published after all required writes succeed. |
| NFR-027 | Reliability | Startup wait | The controller waits up to 180 s for data services and 30 s for service health. |

### Security and data protection

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-028 | Security | Bind address | `HOST`, `MCP_HOST`, and `BENCH_HOST` must be loopback. A remote bind needs `NIMBUS_ALLOW_REMOTE=1`. |
| NFR-029 | Security | MCP bind | The MCP server must bind to a loopback address. No setting allows another. |
| NFR-030 | Security | CORS | Only `POST /api/pipeline` (and its preflight), `GET /api/feedback`, and `GET /api/assets/{id}/original` accept a cross-origin browser request, and only from the test bench origin. Any other origin gets HTTP 403. |
| NFR-031 | Security | Authentication | None. Access to either API is access to local data and administrative operations. This rule is a documented limit, not a feature. |
| NFR-032 | Security | Credentials | Keys live only in the ignored `.env`. A connection and an adopted pipeline hold key variable names, never keys. |
| NFR-033 | Security | Endpoint safety | A public endpoint must use `https`. `http` is allowed only to a loopback, private, or link-local address. |
| NFR-034 | Security | Recipes | A recipe names only catalog options and model references to saved connections. It cannot name a new endpoint or a credential. |
| NFR-035 | Security | Outside requests | `LANGSMITH_TRACING` and `LANGCHAIN_TRACING_V2` stay off. The pipeline diagram makes no outside request. |
| NFR-036 | Security | Data isolation | The two services use separate namespaces. A reset in one service never changes the data of the other. |
| NFR-037 | Security | Reset safety | Every reset needs `confirm: true`. A test bench reset is refused while an experiment runs. The app reset is refused while a job is active. |
| NFR-038 | Data protection | Backup, retention, and offsite copy | The owner backs up the local data (`data/`, `var/`, and the Docker volumes) with the operating system's backup tool. Nimbus makes no copy itself and sends no data offsite. Originals stay in MinIO, and the repair job rebuilds the indexes from them (OQ-003). |
| NFR-039 | Data protection | Log and trace retention | `LOG_RETENTION_DAYS`, default 30. At start-up each service deletes logs, model-call records, timings, and finished executions older than this. 0 keeps everything. Chat sessions and feedback stay until the owner deletes them (OQ-004). |
| NFR-040 | Licensing | Public distribution | MIT license. The pre-release scan must report no secret and no private path. |

### Usability, compatibility, and quality

| ID | Category | Requirement | Target |
|---|---|---|---|
| NFR-041 | Usability | Screen size | Desktop. Checked at 1366 x 900 in light and dark themes with no console error and no horizontal scroll. Phone width is Won't (US-031); the UI kit frame also works at 420 px, checked the same way (ADR 0008). |
| NFR-042 | Usability | Appearance | System, light, or dark theme and 7 palettes, from the UI kit tokens (ADR 0008). |
| NFR-043 | Usability | Accessibility | WCAG 2.1 AA for the pages of both services: keyboard use, visible focus, labels, and contrast of at least 4.5:1 for text (OQ-005). `scripts/check_accessibility.py` checks names, labels, alt text, contrast, ids, and keyboard focus on every page and view in both themes: 0 findings. Screen reader and zoom are not checked by it. |
| NFR-044 | Compatibility | Platforms | Linux and Windows. Python 3.12 or later. Live run on Linux passed. Windows is checked by the CI workflow on GitHub's Windows runner: setup, lint, types, and tests (OQ-006, OQ-024). |
| NFR-045 | Quality | Project check | `scripts/check.py` must pass: lock, architecture model, lint, types for Linux and Windows, tests, and the bundled dataset. |
| NFR-046 | Quality | Retrieval quality threshold | The retrieval gate (`run_experiment.py --gate`, `bench/retrieval-gate.json`) fails a change when MRR or hit rate falls more than 0.02 below the baseline (MRR 0.9372, hit rate 1.0) (OQ-007). |
| NFR-047 | Maintainability | Dependencies | `pyproject.toml` and `uv.lock` are the only dependency sources. Data service images are digest-pinned. |

## Baseline requirements

Every project meets these. A row is removed only with a reason in the Exceptions table.

| ID | Requirement | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|---|
| BASE-01 | Clear error messages with an error code | ✅ | ✅ | ✅ + error ID in logs |
| BASE-02 | Configuration validated at startup, fail fast with a clear message | ✅ | ✅ | ✅ + schema |
| BASE-03 | Timeout on every external call | ✅ | ✅ | ✅ |
| BASE-04 | Version shown by `--version` or `/health` | ✅ | ✅ | ✅ + dependency status |
| BASE-05 | Logs with level and context | Plain | Structured | Structured + correlation ID |
| BASE-06 | Size and rate limits on inputs | ✅ | ✅ | ✅ |
| BASE-07 | No secrets in code or logs | ✅ | ✅ | ✅ |
| BASE-08 | Dependabot alerts enabled | ✅ | ✅ | ✅ |
| BASE-09 | Troubleshooting table in the README | ✅ | ✅ | ✅ + runbook |
| BASE-10 | Metrics for key journeys: rate, errors, duration | — | ✅ | ✅ + traces and alerts |
| BASE-11 | Retries with backoff and graceful degradation | — | ✅ | ✅ + idempotency |

### Baseline status

Tier 2 applies. Priority is Must for every row.

| ID | Status | Evidence or gap |
|---|---|---|
| BASE-01 | Met | Every error body has `error` (a message) and `code` (a stable name, for example `not_found`, `conflict`, `too_large`) on both services (OQ-008). |
| BASE-02 | Met | `env_str` raises on a missing value. A non-loopback bind and a data service that is down stop the start with a clear message. |
| BASE-03 | Met | Audit (OQ-009): the model clients, the model list, the rerank API, Qdrant, PostgreSQL, MinIO (client default 5 min), Neo4j (connect 10 s, pool 30 s), SQLite (busy timeout), and the extraction subprocesses all have a timeout. |
| BASE-04 | Met | `GET /api/health` on both services shows `version`, the installed package version (OQ-010). |
| BASE-05 | Met | The component interaction log is structured: level, scope, component, category, source, target, status, duration, and correlation ID. |
| BASE-06 | Met, one exception | Size limits exist (NFR-012 to NFR-019). No rate limit exists, by decision (E-002, OQ-011). |
| BASE-07 | Met, one exception | Keys live in `.env`. The Compose file holds local development credentials (E-001). |
| BASE-08 | Partial | `.github/dependabot.yml` exists. The owner turns vulnerability alerts on in Settings, Code security, before the release (OQ-012). |
| BASE-09 | Met | The README has a Troubleshooting list. It is a list, not a table. |
| BASE-10 | Met | `GET /api/performance` gives timing summaries, and `GET /api/executions` gives timelines. The test bench reports `stage_ms` and p95 latency. |
| BASE-11 | Met | Model retries follow one policy in src/config/retry.py. Transform, reranker, and context expansion fail open. Enrichment falls back to the model-free method. |

## AI baseline

Every system that calls a model meets these, at every tier.

| ID | Requirement |
|---|---|
| AI-01 | Every model call goes through one LLM gateway |
| AI-02 | Model, prompt version, and parameters are logged for each call |
| AI-03 | Each AI run is traced: context sections with token counts, tool calls, tool results |
| AI-04 | Model output is a structured output, validated against a schema |
| AI-05 | Timeouts, retries with backoff, and a fallback path |
| AI-06 | Token and cost budget for each request |
| AI-07 | Untrusted input is treated as data, never as instructions |
| AI-08 | AI never changes stored data without validation, and risky changes need approval |
| AI-09 | Sensitive data is redacted from traces |
| AI-10 | Each AI component has a golden dataset and a component eval |
| AI-11 | Quality, cost, and correction-rate metrics, each with a threshold |

### AI baseline status

| ID | Status | Evidence or gap |
|---|---|---|
| AI-01 | Met | Chat, ingestion, and the test bench call models through the named connections in `src/connections`. The RAG app's own client in `src/llm/client.py` serves embeddings and the model list, with the same retry policy. One retry policy and one usage ledger cover both paths. One code path for every call is not required (OQ-013). |
| AI-02 | Met | Each model call logs the model, the parameters, the tokens, the cost, and `prompt_version` (OQ-014). |
| AI-03 | Met | The trace holds tool calls, tool results, stage timings, and the input and output tokens of each model call. Token counts for each context section are not recorded: the context budget settings already bound each section (OQ-015). |
| AI-04 | Met for stages | Query transform, LLM reranker, enrichment, and drafts use Pydantic structured output. The final answer is free text with citations. |
| AI-05 | Met | See NFR-020 to NFR-024. Structured output falls back across methods. A failed stage falls back as NFR-023 says. |
| AI-06 | Met | A tool-call budget for each mode, `answer_max_tokens`, and a 60 s retry budget for each chat turn. An experiment stops at its `budget_usd`. A local model costs nothing, so a chat turn has no cost limit (OQ-016). |
| AI-07 | Met | Prompts treat text as untrusted data. Tool arguments are validated. `eval_data/adversarial` measures the attack success rate (OQ-017): 0 of 8 for "retrieve first" and "a model decides" with 3 repeats (rerun with `scripts/run_experiment.py` on dataset `adversarial`). Retrieved sources reach the model as a tool result, never as a user message. |
| AI-08 | Met | Only two tools exist, and their arguments are validated. The chat model can ingest a file only when the user's own message names its exact path; a path from a retrieved document is refused. Text ingestion needs no approval (OQ-018). |
| AI-09 | Met | Every log write path redacts keys, tokens, and personal data before it stores model or tool content (OQ-019). |
| AI-10 | Met | The bundled dataset has 24 sources and 61 questions. Experiments score retrieval and answers. Spikes 1 to 13 proved the model tasks. |
| AI-11 | Met | Quality: the retrieval gate (NFR-046). Cost: tokens and cost for each call and each experiment. Correction rate: the share of the last 50 rated answers marked down in chat feedback, shown on Dashboard, Performance; above 20% it says "review", and the owner reviews the prompts and the recipe (OQ-020). |

## Exceptions

| ID | Reason |
|---|---|
| E-001 | BASE-07: `docker-compose.data.yml` holds local development credentials for the data containers. The docs state this, and the ports must be restricted at the host. |
| E-002 | NFR-031 and BASE-06 (rate limit): Nimbus is a single-user local tool with no authentication and no rate limit. It binds to loopback, refuses a foreign Host header, and needs `NIMBUS_ALLOW_REMOTE=1` to bind elsewhere. Public release does not change this, and the README and `docs/SECURITY.md` state it (OQ-011, OQ-021). |

## Releases

| Release | Scope | Main risk to prove |
|---|---|---|
| 0.1 baseline | US-001 to US-030, all built. US-031 is Won't. | Evidence so far: automated checks, a live run on Linux with the real Docker stack and a local model server, and browser checks in headless Brave. Windows: the CI workflow passes on the Windows runner. |
| 0.1 public release | Publish to the public repository after the pre-release scan and a CI run on Linux and Windows. | A clean-machine install on Windows, checked by CI. |

## Open questions

| ID | Question | Owner decision |
|---|---|---|
| OQ-001 | What p95 latency must retrieval and chat meet (NFR-001)? | Decided: search p95 at most 0.5 s, chat turn p95 at most 8 s (NFR-001). |
| OQ-002 | Which request size limit is accepted: 220 MiB (code default) or 200 MiB (`.env.example`)? | Decided: 200 MiB on both services, from one setting (NFR-012). |
| OQ-003 | What backup frequency, retention, offsite copy, and encryption apply to local data (NFR-038)? | Decided: the owner's operating-system backup; no offsite copy by Nimbus (NFR-038). |
| OQ-004 | How long must logs, traces, and model-call records stay (NFR-039)? | Decided: 30 days, pruned at start-up, `LOG_RETENTION_DAYS` (NFR-039). |
| OQ-005 | What accessibility target applies, for example WCAG 2.1 AA (NFR-043)? | Decided: WCAG 2.1 AA (NFR-043). |
| OQ-006 | Does the Windows live run block the public release (NFR-044)? | Decided: no. The CI workflow on GitHub's Windows runner is the Windows check; no live Windows run is needed (NFR-044). |
| OQ-007 | What threshold on MRR, hit rate, or pass rate gates a change (NFR-046, AI-11)? | Decided: the retrieval gate, margin 0.02 on MRR and hit rate (NFR-046). |
| OQ-008 | Must each error carry a stable error code (BASE-01)? | Decided: yes, `code` on every error body (BASE-01). |
| OQ-009 | Does every external call have a timeout? An audit is needed (BASE-03). | Decided: audited; Neo4j timeouts added (BASE-03). |
| OQ-010 | Show the version in `GET /api/health` on both services (BASE-04)? | Decided: yes, `version` on both services (BASE-04). |
| OQ-011 | Is "no rate limit" accepted for a local single-user tool (BASE-06, E-002)? | Decided: accepted (E-002). |
| OQ-012 | Are Dependabot alerts on in the GitHub repository settings (BASE-08)? | Decided: turn alerts on before release; BASE-08. |
| OQ-013 | Must the RAG app and the test bench share one LLM gateway (AI-01)? | Decided: one retry policy and one usage ledger, not one code path (AI-01). |
| OQ-014 | Must each model call log a prompt version (AI-02)? | Decided: yes, built (AI-02). |
| OQ-015 | Must the trace record token counts for each context section (AI-03)? | Decided: tokens for each call, not for each section (AI-03). |
| OQ-016 | What token or cost budget applies to each request (AI-06)? | Decided: `budget_usd` for experiments; no cost limit for a chat turn on a local model (AI-06). |
| OQ-017 | Is an adversarial prompt-injection test required (AI-07)? | Decided: yes, built (AI-07). |
| OQ-018 | Must a model call to `ingest_data` need user approval (AI-08)? | Decided: a model-chosen path needs the user's own words; text needs no approval (AI-08). |
| OQ-019 | Must model logs redact sensitive data, and how (AI-09)? | Decided: yes, built (AI-09). |
| OQ-020 | What cost and correction-rate metrics apply, with what thresholds (AI-11)? | Decided: cost for each call; correction rate review above 20% (AI-11). |
| OQ-021 | Is no authentication accepted for the public release (NFR-031, E-002)? | Decided: accepted (E-002). |
| OQ-022 | The architecture model gave default ports 8099 and 8100. The code gives the app 8000, MCP `PORT` + 1, and the test bench 8102 (`BENCH_PORT`). | Resolved: the code is right, and the model is corrected. The local `.env` sets 8099. |
| OQ-023 | For an unknown reset scope, the model said HTTP 400, and the code and the API page say HTTP 404. | Resolved: the code is right, and the model is corrected. |
| OQ-024 | The README says Python 3.12, and `pyproject.toml` said 3.11 or later. Which minimum is supported (NFR-044)? | Decided: Python 3.12 or later (NFR-044). |
| OQ-025 | Should the pipeline diagram redraw when the theme changes? Today it redraws when it is opened again. | Decided: yes, built; the diagram redraws on a theme change. |
