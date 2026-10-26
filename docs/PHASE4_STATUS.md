# Phase 4 verification status

Phase 4 is complete. The interrupted handoff on 26 October 2026 has been resumed and its outstanding checks completed.

- All 206 model/scenario comparisons and 1,030 fold fits finished successfully.
- Input, code, and aggregate-output provenance checks passed.
- All 206 local OOF files passed development-row and label-alignment checks.
- All 14 full-tier and zero-mask references matched Phase 3 predictions.
- Notebook 04 executed successfully, including checks of shared masks, zero-mask references, training isolation, and structural schema aliases.
- Three exported figures were visually reviewed for readability.
- Generated evidence tables and missingness interpretation are complete.
- Frozen cohorts, partitions, and primary cleaning rules remain unchanged. No held-out test evaluation occurred.

## Reproduction and evidence

Use the project virtual environment:

```powershell
python scripts/run_resource_experiments.py
python scripts/summarize_resources.py
python scripts/run_eda.py --notebook notebooks/04_resource_experiments.ipynb
```

The first command regenerates the full batch; it does not resume midway. Aggregate results are under `results/resources/`, with final provenance in `run_metadata.json`. Local record-level predictions remain Git-ignored. The executed notebook and `RESOURCE_RESULTS.md` / `RESOURCE_FINDINGS.md` provide the evidence handoff.

## Next phase

Phase 5: development calibration, explanations, error analysis, and model-selection preparation. Any tuning budget must be explicitly frozen before running it. Final held-out evaluation follows later, after model and policy choices are frozen.

The user's existing notebook 03 kernel-display-name change remains preserved and excluded from the Phase 4 commits.
