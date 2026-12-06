# Spike: ingestion speed with model enrichment

**Question:** How long does model enrichment (summary, keywords, 3 questions per chunk) take on the bundled dataset with Gemma 4 E4B?

**Pass test:** a measured time. The owner decides if it is acceptable.

**Time box:** 1 hour.

**Setup:** Linux, LM Studio with 4 parallel slots, `json_schema` output. The text sources of the bundled dataset only.

**Run:** `.spikes/dependencies/out/.venv/bin/python .spikes/enrichment-speed/run.py BASE_URL MODEL CONCURRENCY WORDS_PER_CHUNK`

## Result

| Chunks | Words each | Parallel calls | Valid | Total time | For each chunk |
|---|---|---|---|---|---|
| 21 | 120 | 1 | 21 | 141 s | 6.7 s |
| 21 | 120 | 4 | 21 | 68 s | 3.2 s |
| 33 | 60 | 4 | 33 | 100 s | 3.0 s |

Status: **passed.** The owner accepted this speed. About 3 s for each chunk with 4 parallel calls, so about 1 minute for each 20 chunks. A dataset of 1,000 chunks takes about 50 minutes for each ingestion recipe that turns on enrichment.

## Decision

1. Enrichment runs with the LM Studio slot count (4) as its default concurrency.
2. The test bench shows the estimated time before an experiment starts: chunks x 3 s / slots, for each recipe with enrichment.
