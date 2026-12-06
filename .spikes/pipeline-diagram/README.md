# Spike: pipeline diagram with Cytoscape.js

**Question:** Can Cytoscape.js, served from a local file, draw a saved recipe as a read-only pipeline in the fixed stage order, in the dark dashboard theme, with node click and hover, and with no console errors?

**Pass test:**

1. One real ingestion recipe and one real retrieval recipe render from `GET /api/testbench/catalog` and `GET /api/testbench/recipes` data.
2. The retrieval diagram fans search out into its branches and shows the reranker chain (0 to 3 nodes).
3. A node click and a hover report the stage, its option, and its model.
4. Headless Brave reports no console errors.
5. The library file and its license are pinned; the file size is recorded.

**Time box:** 2 hours.

**Setup:** Cytoscape.js 3.35.0 from the npm registry (MIT). Headless Brave over the DevTools protocol, 1366 x 900. The running Nimbus server on port 8099.

**Run:** open `.spikes/pipeline-diagram/page.html` through the check script in this folder.

## Result: passed

| Check | Result |
|---|---|
| Library | Cytoscape.js 3.35.0, MIT, `dist/cytoscape.min.js` 442,752 bytes. Tarball sha1 `2049a927…ea750` and sha512 match the npm registry. File sha256 `71fa9ebe…70cd94`. |
| Load | 47 ms to load into the dashboard page |
| Ingestion recipe "Gemma summary + questions" | 12 nodes, 13 edges: a fan-out to summary, keywords, and questions, and to 3 stores |
| Retrieval recipe "R3 + LLM scores" | 12 nodes, 13 edges: a fan-out to 3 search branches, 1 reranker node |
| Mouse | Real mouse events gave `hover:summary` then `tap:summary`; the node was selected. The same for `rerank_0`. |
| Console | No errors |

Screenshots: `out/ingestion.png`, `out/retrieval.png` (not committed).

## Decision

1. Build the diagram with Cytoscape.js 3.35.0. Copy `cytoscape.min.js` and its `LICENSE` into `src/api/static/vendor/`, and record the sha256.
2. Use the preset layout: one column for each stage, rows for fan-outs. No layout extension is needed.
3. Build fix: a long model id overflows its node (`default/text-embedding-embeddinggemma-2`). Show the model id without the connection in the node, shorten it with an ellipsis, and show the full reference on hover.
4. A retrieval recipe with 3 rerankers is 14 columns wide. Fit the diagram to its panel and keep pan and zoom.
