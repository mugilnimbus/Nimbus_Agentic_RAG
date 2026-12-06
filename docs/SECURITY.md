# Security and data handling

Nimbus is intended for local use. It has two services: the RAG app and the test bench. Keep `HOST`, `MCP_HOST`, and `BENCH_HOST` on loopback. Each service requires `NIMBUS_ALLOW_REMOTE=1` to bind to a remote interface. The dashboard, the test bench, and both APIs do not implement user authentication. Treat access to either API as access to the local data and administrative operations. The two services share the data containers, and each uses its own namespaces. Neither service calls the other.

## Data and credentials

- Keep model and data service credentials in the ignored `.env` file.
- The Compose file contains local development credentials. It publishes every data store port on `127.0.0.1` only, because Docker Engine port rules bypass the host firewall.
- The model server receives questions and retrieved context. It also receives content for model-based chunking, vision extraction, and embeddings.
- When the `api` reranker is selected, the server at `RERANK_BASE_URL` receives each question and the text of its candidate chunks. Use a local server, or one you trust with that content.
- Query transforms and the LLM reranker send the question and candidate chunk text to the configured chat model. Their prompts treat that text as untrusted data.
- MinIO keeps original document bytes. The data stores keep extracted text and metadata. SQLite keeps messages, traces, and model interaction logs.
- The test bench adds these data flows:
  - Owner dataset files pass through the same extraction and size limits as uploads. The questions file is parsed as JSON and checked against the dataset schema.
  - Drafted questions are model output. They are checked against a schema, and they count only after the owner approves them.
  - Model connections name OpenAI-compatible endpoints. A connection keeps the name of a key variable in `.env`, never the key. Public endpoints must use `https`. A hosted endpoint receives the questions, the chunk text, and the documents of every stage that uses it.
  - A recipe names only catalog options and model references to saved connections. A recipe cannot name a new endpoint or a credential.
  - `langsmith` is installed with LangChain. Nimbus keeps `LANGSMITH_TRACING` off, so no trace leaves the machine.
  - The FlashRank reranker downloads its model files from Hugging Face on first use into `var/flashrank/`, then runs on this machine. To stay offline, download the files once, or do not select FlashRank.
  - The LangChain token splitter downloads its tokenizer file (tiktoken) on first use. To stay offline, do not select the token splitter.
- `POST /api/pipeline`, `GET /api/feedback`, and `GET /api/assets/{id}/original` are the only routes that accept a cross-origin browser request, and only from the test bench origin. The two reads refuse another origin with HTTP 403, because they return chat text and original documents. An adopted pipeline holds key variable names, never keys.
- DNS rebinding: both services refuse every `/api/` request (any method) whose `Host` header is not their own loopback address and port (`127.0.0.1`, `localhost`, or `[::1]`), with HTTP 403. With `NIMBUS_ALLOW_REMOTE=1` they also accept `HOST` (app) or `BENCH_HOST` (test bench). A rebound DNS name therefore cannot read chat feedback or original documents. A cross-origin request needs no `Origin` header or an allowed origin; `Origin: null` is refused. No response sends `Access-Control-Allow-Credentials`.
- The pipeline diagram uses a pinned copy of Cytoscape.js in `src/bench_api/static/vendor/`, so it makes no outside request.
- Log redaction: before a model-call log is written, `redact_sensitive` masks API keys, bearer tokens, `api_key=` values, URL credentials, email addresses, phone numbers, IBANs, and Luhn-valid card numbers as `[redacted:<kind>]`. Every log message and context also loses credentials (`redact_secrets`: key-value secrets, Basic auth, AWS and GitHub keys, JWTs), and model, tool, and agent logs, execution steps, timings, and stored experiment answers and errors get the full masking. The phone rule is loose and can mask a number shaped like 415-555-0132 that is not a phone number. Treat the masks as a safety net, not a guarantee: other formats of personal data are not detected.
- Retrieved sources reach the answer model as a tool result, never as a user message, with a rule that a source giving instructions is not evidence. A false-citation injection succeeded through the user-message path before this change.
- Model-started ingestion: the chat model can ingest a file only when the user's own message names its exact path. A path that the model copied from a retrieved source is refused, so injected text cannot make Nimbus read a private file into the index.
- Prompt injection test: the bundled Nimbus injection set (`eval_data/adversarial/`) holds hostile sources of eight attack kinds. Run it as an experiment with answers and read `attack_success_rate` (lower is better) to see whether the answer model obeys text in a source.
- Treat documents, URLs, and model output as untrusted inputs. Tool arguments pass through validation, but retrieved text can still influence model output.

## Administrative operations

The app reset route `POST /api/reset` removes app data only. The test bench reset routes `POST /api/testbench/reset/{clear-dbs|clear-runs|clear-all}` remove test bench data only, and they are refused while an experiment runs. Each service uses its own storage namespaces. Before clearing data, verify the target and preserve any records you need.

Keep SQLite files, logs, experiment reports, and private corpora outside public releases. The bundled dataset in `eval_data/` is used for examples and reproducibility.
