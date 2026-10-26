# Project decisions

## 2026-10-26: implementation ownership

The project owner will perform all technical work alone. Report and slide authoring are assigned separately to other group members. The technical owner supplies reproducible evidence and reviews technical accuracy. The research scope remains as described in the proposal; optional experiments may be deferred to protect the core milestones.

## 2026-10-26: repository hygiene

Use the existing repository on `main`. Keep raw/processed data, partition manifests, row-level predictions, model binaries, temporary previews, environments, and submission bundles out of Git by default. Track code, configuration, aggregate evidence, and documentation. Revisit artifact sharing deliberately at release time.

## 2026-10-26: Phase 1 acquisition and reusable EDA

Pin both proposal-cited version 1 datasets. Retain raw bytes and verify checksums. Preserve Tanzania's binary labels and Bangladesh's three labels pending the Phase 2 task protocol; do not pool datasets. Reproduce Bangladesh's paper filter in memory for audit without deleting raw records. Unresolved units and label timing must remain explicit.

All numerical EDA lives in an executed Jupyter notebook backed by reusable Python modules. CLI scripts acquire and audit data; a future dashboard should import the same functions. Aggregate outputs may be tracked; names and row-level data remain local.

## 2026-10-26: protocol v1.0 and frozen partitions

Use separate binary Tanzania and three-class Bangladesh tasks. Tanzania v1 uses six age/first-visit measurements; anthropometry and hemoglobin are deferred. Unresolved units remain source-scale dataset-only variables. Apply Bangladesh paper eligibility, numeric parsing, basic consistency checks, and paired BP-order validation without fitting statistics. Preserve duplicates but group complete nonidentifier/nontarget raw copies during splitting. Reserve outer fold 0 with seed 20261026; use five development folds with seed 20261027. Full rationale and future training/evaluation rules are in `EXPERIMENT_PROTOCOL.md`.

The pressure-order check changes the paper-only Bangladesh preparation: 19 records retain membership but have both BP values marked missing. This departure and a development-only sensitivity comparison are explicit. Test results cannot select preprocessing rules.

## 2026-10-26: prespecified full-feature development baselines

Fix five model configurations in `configs/baselines_v1.json` before training. Fit preprocessing independently inside each of the frozen development folds, using explicit feature selectors. Reject source/config checksum drift, probability-class mismatches, and invalid validation coverage. Keep test records out of the training runner. Save only aggregate metrics to Git; local fold pipelines and out-of-fold records remain ignored.

Normalize validated probability rounding drift in float64 before log loss (maximum sum tolerance 1e-6); reject larger errors. This corrects numerical representation, not calibration. Full-feature comparisons are preliminary and do not finalize the safety-prioritized model selection.

## 2026-10-26: portable provenance correction

Normalize line endings only when fingerprinting Git-controlled code/configuration/aggregate JSON. Git converts text line endings, so byte-exact fingerprints of these files could reject an identical fresh checkout. Migrate the protocol configuration fingerprint only after validating all frozen cohort/split digests. Preserve byte-exact raw and prepared-data checksums. No scientific rules or partition memberships change.
