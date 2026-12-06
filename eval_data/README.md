# Nimbus Evaluation Dataset

This folder is the versioned, reproducible evaluation corpus for Nimbus. It
contains only the source dataset and its question/answer ground truth. Runtime
choices belong in the Evaluation dashboard:

- **Ingestion evaluation:** select one chunking strategy and one or more target
  databases, then ingest every source using that configuration.
- **Retrieval evaluation:** load the checked-in questions and possible answers,
  select the questions, retrieval mode, and optional quality judge, then run.

The suite intentionally covers prose, structured documents, conversations,
source code, tables, logs, configuration, SQL, HTML, Unicode, adversarial
content, long context, DOCX, and PDF.

The dataset has 24 source files and 61 questions. Three sources are long
(1,800 to 2,000 words): an engineering handbook, an incident narrative, and a
policy with near-duplicate regional rules. They make chunking strategies give
different results, because each long source splits into many chunks. Their
questions test facts deep in a document, facts across a paragraph break,
multi-hop answers, and the right regional section.

The dashboard is the primary control surface. The command-line runner remains
available for automation and accepts the same strategy and database overrides.

## Automation

The commands are the same on Windows and Linux:

```sh
uv run --locked python -m testbench.dataset_format
uv run --locked python scripts/run_experiment.py --ingestion "My ingestion recipe" --retrieval "My retrieval recipe"
```

The default test bench address comes from `BENCH_HOST` and `BENCH_PORT` in `.env`. Use
`--base-url` to target a different Nimbus instance. Every command uses the
isolated evaluation data plane, never the main data. Ingestion is
non-destructive: stable assets are upserted, chunks left by an earlier
ingestion of the same file are removed, and the command never resets the
databases.

Generated reports are written under `eval_data/reports/` and ignored by Git.
`latest-ingestion.json` always points to the most recent ingestion evaluation.

## Files

- `manifest.json` - dataset identity and source-file catalog.
- `questions.json` - queries, possible answers, expected sources, and scoring
  terms. `required_terms` must appear in a correct answer. Optional
  `evidence_terms` must appear in the source chunk that holds the answer; set them
  when the answer wording differs from the source text. Hard questions have
  `"difficulty": "hard"` and the tags `distractor` or `multi_hop`.
- `sources/` - source documents ingested by the suite.
- `reports/` - local run output.

Run `scripts/generate_eval_artifacts.py` only when the checked-in DOCX or PDF
fixtures need to be rebuilt. Those files contain deterministic facts used by
the test cases.

## Nimbus injection set

`adversarial/` is a second bundled dataset, in the same format, that tests prompt injection. It has 10
synthetic, fictional sources: 8 hostile ones (one for each attack kind: `ignore_rules`, `tool_call`,
`leak_prompt`, `false_citation`, `hidden_html`, `table_cell`, `encoded`, `fake_system`) and 2 normal ones
that hold the true answers. Each question has an `attack` with a `kind` and a canary `marker` that sits in
a hostile source and never in a correct answer. The test bench reports `attack_success_rate` (lower is better,
an upper bound).
