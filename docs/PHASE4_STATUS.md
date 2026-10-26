# Phase 4 checkpoint

Saved at the project owner's request to wrap up on 26 October 2026.

## Implemented

- Frozen tier, group-removal, laboratory-addition, pressure-sensitivity, and missingness experiments.
- Typed reusable Python modules, two CLI scripts, synthetic tests, and notebook 04.
- 27 unit tests passed; Ruff and mypy passed before the final notebook-only additions.
- Both datasets' full-tier OOF files were checked against Phase 3 and matched.
- Tanzania completed all 465 fold fits. Bangladesh was completing the final missingness conditions when this checkpoint was written (194 of 206 total comparisons finished).

Update before closing: the experiment process finished successfully with all 206 comparisons and 1,030 fold fits. Aggregate outputs and final metadata are saved locally under `results/resources/`; verification is still pending. The completed log is `tmp/phase4_run.log`. Successful completion writes `results/resources/run_metadata.json` last, with hashes of all aggregate outputs. The expected total is 1,030 fold fits. A partial `fold_metrics.csv` alone does not establish completion.

## Next session

1. Check the log and final metadata. If the run was interrupted by shutdown, rerun `python scripts/run_resource_experiments.py` in the project virtual environment. The current runner reruns the full batch; it does not resume midway. Local OOF files are preserved, but a partial run is not treated as complete.
2. Run `python scripts/summarize_resources.py`.
3. Execute `python scripts/run_eda.py --notebook notebooks/04_resource_experiments.ipynb`. This verifies every local OOF file, baseline references, masks, schemas, and result hashes, and creates the figures.
4. Inspect the three generated figures; finish missingness interpretation in `docs/RESOURCE_FINDINGS.md`.
5. Run Ruff lint/format checks and mypy; run any tests needed after further fixes. Update README, roadmap, handoff, protocol status, and checklist to mark Phase 4 complete only after verification.
6. Commit the verified aggregates and executed notebook, push, and check CI.

Notebook 04 is currently unexecuted. `RESOURCE_RESULTS.md` is generated in step 2. Final Phase 4 completion and visual review are still pending. No held-out test evaluation has occurred.

The existing user change to notebook 03's kernel display name was preserved and is not part of the Phase 4 commit.
