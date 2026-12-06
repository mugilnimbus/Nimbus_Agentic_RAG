# Retrieval regression gate

`retrieval-gate.json` holds the gate: the dataset, the two recipes (stages), the margin, and the baseline MRR and hit rate.
The gate runs one retrieval-only experiment and fails when MRR or hit rate is more than the margin below the baseline.

- Check: `uv run python scripts/run_experiment.py --gate` (exit code 0 passes, 1 means a regression, 2 means the gate could not run: bench unreachable, recipe refused, dataset missing, experiment failed, or timeout)
- Update the baseline: `uv run python scripts/run_experiment.py --gate --update-baseline`

Update the baseline only on purpose, after a change that is meant to move retrieval. Never update it to make a failing gate pass.
The gate needs the test bench and the model server (embedding model) running.
