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

## Phase 4 design freeze (26 October 2026)

- Keep all five Phase 3 estimators and their parameters fixed for structural tiers, leave-one-group-out ablations, laboratory additions, and the blood-pressure-rule sensitivity. No tuning or final selection occurs in this phase.
- Select two full-feature families per dataset for the larger missingness sweep using the existing macro-F1 eligibility margin and recall-first ranking. This selects Logistic Regression/Decision Tree for Tanzania and Random Forest/XGBoost for Bangladesh.
- Refine random cell masking to measurement-group masking so systolic and diastolic BP are unavailable together. Other individual measurements, including age, have separate draws. Masks use the prespecified rates/seeds, are label-independent, and are shared across estimators and missingness modes. The zero-rate condition is one common reference.
- Average seed replicates within each development fold before calculating curve means and fold SD. Do not treat repeated masks as independent records or present fold SD as a confidence interval.
- Retain the primary BP consistency rule. The sensitivity arm restores only positive finite reversed/equal source pairs for existing development IDs; it does not rewrite frozen features or folds.
- Serialize and reload-check Phase 4 pipelines in memory for size measurement. Save local OOF evidence and aggregate metrics rather than hundreds of large fold model files. Models can be regenerated from the frozen configuration. No patient-level artifacts are added to Git.

Detailed methods were written before execution in `RESOURCE_METHODS.md` with configuration `configs/resources_v1.json`. These choices affect the experiment design, not the frozen cohort, labels, or partitions.

## Phase 5 completion (27 October 2026)

The design in `REVIEW_METHODS.md` and `configs/review_v1.json` was frozen before execution on 26 October; verification and the notebook were completed after the usage-limit interruption. All 40 outer fits and the explanation stages completed successfully before resumption. The four raw reference predictions match Phase 4.

Retain the existing eligibility/recall-first selection rule even when it conflicts with probability scores. This selects raw Bangladesh full Random Forest after rounded classification-score ties and a size tie-break; it selects sigmoid for Bangladesh reduced XGBoost and both Tanzania Logistic Regression tiers. No clinical threshold is inferred.

Freeze these recipes in `configs/final_evaluation_v1.json` for the later test phase. Keep Phase 3 estimator parameters fixed; the optional tuning extension is deferred and not represented as completed optimization. Explain grouped high-risk probability using exact coalition enumeration implemented in the repository, with BP as one player and training-only empirical backgrounds. Individual errors and background records stay local; public results are aggregates.

The final Bangladesh full/reduced comparison involves different model families and must be interpreted as a selected-configuration comparison. Phase 4 same-model tiers supply the controlled availability contrasts. No held-out test outcome has been inspected or used for these decisions.


## Phase 6 completion

Final methods and runner were committed (`a440723`) before held-out evaluation.
The run used the existing four recipes without tuning, 1,000 paired whole-group
bootstrap draws, and percentile intervals. All final pipelines were fitted on
development data and reload-checked before test prediction. Completed reruns
verify hashes; no automatic overwrite or repeated test optimization is allowed.
The immutable Phase 5 plan records pre-test status, while completion is recorded
in results/final/metadata.json. See FINAL_FINDINGS.md for outcomes and the
zero-event bootstrap limitation. Prototype work uses these saved artifacts.

Final aggregate files retain byte-exact line endings via `.gitattributes`,
matching the frozen evaluator output checksums across Git checkouts. This
packaging correction changes no evaluation code, predictions, or statistics.


## 27 October 2026: dashboard and complete authorship scope

The project owner explicitly approved pushing the three Phase 6 commits,
including aggregate evaluation results, to the configured private repository.
Individual records and model binaries remain excluded.

The user requested a dashboard for inference, visualization, and explaining how
the tool can be used. Phase 7 now requires this dashboard; see DASHBOARD_PLAN.md.
The earlier report/slide delegation decision is superseded: the project owner
and coding assistant will also draft the report and slides. Remaining phases
are 7 dashboard, 8 report, 9 slides/demo, and 10 reproduction/submission.
This change does not reopen model selection or held-out evaluation.


## Phase 7 first checkpoint

Given the user's limited remaining usage, implement and verify a bounded
checkpoint: reusable inference with trusted artifact checks, local Streamlit
UI, synthetic input validation, final results, and usage guidance. No frozen
model or evaluation changes. app/README.md records unfinished dashboard scope
and the next verification steps; Phase 7 is explicitly still in progress.


## 27 October 2026: advance technical reproduction; defer documents/package

At the user's request, Phases 8 and 9 wait for report/slide templates. Perform
the technical portion of Phase 10 now. No submission archive, manifest,
package inspection, final document export inspection, or upload is included.
Dashboard checkpoint status remains unchanged. A fresh isolated environment
must not inherit user/system packages. Rebuild raw-data audit and preparation
in scratch space, compare representative development fits, and verify existing
final artifacts without generating new test predictions. This is a same-owner
reproduction check, not an independent teammate or complete experiment rerun.


The clean-environment check reproduced audit/preparation exactly and two
representative development folds within absolute tolerance 1e-8. SciPy,
joblib, and threadpoolctl are pinned to the original experiment versions;
`requirements-reproduction-win-py314.txt` records the complete tested Windows
dependency snapshot. No original scientific artifact was overwritten and no
new test prediction was generated. Evidence is in `results/reproduction/`.


## 27 October 2026: complete Phase 7

Completed calibration, resource, tier, missingness, ablation, and interpretation
views with verified aggregate provenance. Added invalid-input and evidence
failure tests and a repeatable Edge browser check. All 58 tests, Ruff checks,
and mypy pass. Real frozen-model inference and desktop/narrow-screen rendering
were exercised; screenshots were visually reviewed. See DASHBOARD_DEMO.md and
results/figures/dashboard/. This supersedes the working-checkpoint status.
Frozen scientific results are unchanged. Reports/slides await templates and
submission-package checks remain deferred.
