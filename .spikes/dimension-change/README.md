# Spike: embedding size change after Clear DBs

**Question:** After Clear DBs, can the evaluation indexes take an embedding model of a different size, with no dimension error?

**Pass test:** ingest with one size, clear, then ingest with another size. No error, and search works.

**Time box:** 1 hour.

**Setup:** Linux, Qdrant from `docker-compose.data.yml`, Nimbus's own `QdrantProjection` on a throwaway collection `spike_dimension_change`. Model A: EmbeddingGemma 2 (768). Both installed embedding models have 768 dimensions, so size B is a 384-dimension stand-in. The risk is the store path, not the model.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/dimension-change/run.py http://127.0.0.1:6390 BASE_URL text-embedding-embeddinggemma-2`

## Result

| Step | Result |
|---|---|
| Ingest 21 chunks with size 768 | 21 points, collection size 768, search returns 3 hits |
| Upsert with size 384, no clear | Refused: "uses 768 dimensions; current embedding uses 384" |
| `clear()`, then ingest with size 384 | 21 points, collection size 384, search returns 3 hits |
| `clear()` | Collection removed |

Status: **passed.** Qdrant is the only store that holds vectors.

## Decision

1. Clear DBs calls `clear()` on each evaluation vector collection. This also resets the cached size in the projection object.
2. The experiment runner clears the indexes before each ingestion recipe, as planned. The size check stays: it stops a mixed-size index.
3. A real second model size is not tested. Add one (for example a 384-dimension model) when the owner installs one.
