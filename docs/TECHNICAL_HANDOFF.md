# Shared evidence index for the report and slides

## Ownership

Updated 27 October 2026: the project owner and coding assistant handle the technical work, dashboard, report writing, and slide design together. This file remains the evidence index for drafting; there is no pending external author assignment. Course deadlines and format requirements remain to be confirmed.

## Current evidence status

Phase 1 acquisition and initial EDA are complete. Use `DATA_AUDIT.md`, `DATA_COMPATIBILITY.md`, the executed EDA notebook, and `results/audit/` for verified dataset facts. Development results and final Phase 6 held-out results are available in the evidence sections below. Tanzania is binary; Bangladesh has 6,103 raw rows and 6,058 after reproducing paper filters. Do not present anticipated model performance as a finding.

## Handoff package for each milestone

- Methods notes: dataset version, task/labels, eligible population, feature tiers, splits, preprocessing, models, tuning, and seeds.
- Aggregate results: machine-readable tables, metric definitions, denominators, uncertainty, and run/commit identifiers.
- Figures: exported plots with captions, units, sample sizes, and a one-sentence interpretation.
- Limitations: label provenance, missingness assumptions, leakage checks, compatibility limits, and unsupported claims.
- Sources: dataset citations and verified references for claims used in the write-up.
- Prototype: synthetic demonstration cases, launch instructions, expected behavior, and supported inputs.

## Review and freeze

Label all development-stage evidence PRELIMINARY. In Week 14, supply a frozen evidence bundle and record its code revision and result identifiers here. Report/slide authors should use those files rather than transcribing numbers from screenshots. The technical owner reviews all numerical and methodological claims before final export.

## Pending

- Report drafting: project owner with coding-assistant support (Phase 8).
- Slide drafting/design: same working pair (Phase 9).
- Course deadline and format: not yet provided.
- Frozen evaluation methods revision: `a440723`; final evidence: `results/final/metadata.json` and the Phase 6 artifacts below.

## Phase 2 evidence

Use `EXPERIMENT_PROTOCOL.md`, `configs/protocol_v1.json`, `results/protocol/v1_summary.json`, and notebook 02 for Methods. Tanzania: 7,053 development / 1,764 test records. Bangladesh: 4,846 / 1,212. Five development folds are frozen per dataset. These are cohort and design results, not prediction performance. Preserve the distinction between raw completeness and missing values introduced by parsing/consistency rules.

## Phase 3 evidence

Use `BASELINE_METHODS.md`, `BASELINE_RESULTS.md`, notebook 03, and `results/baselines/` for development results. The experiment includes 50 fold fits and 10 model/dataset configurations. Report mean and fold standard deviation explicitly, and distinguish pooled out-of-fold confusion matrices from fold means. Do not label these as test-set or clinical-validation results. No final model has been selected.

## Phase 4 evidence (development; preliminary for final submission)

Use `RESOURCE_METHODS.md`, `RESOURCE_RESULTS.md`, `RESOURCE_FINDINGS.md`, notebook 04, and `results/resources/`. The 206 comparisons comprise 1,030 development fold fits. Figures are `results/figures/resource_tiers.png`, `resource_ablations.png`, and `resource_missingness.png`.

Report structural removal separately from intermittent missingness, and distinguish validation-only masking from training-plus-validation masking. For missingness curves, seeds are averaged within folds before calculating fold SD; these are not confidence intervals. All 206 local prediction files passed development-coverage checks, and all 14 full-tier/zero-mask references matched Phase 3. Do not describe increased Tanzania recall under heavy training masks without also reporting the loss of macro-F1. No final model, clinically safe tier, or held-out result is available yet.

## Phase 5 evidence (development; not final test results)

Use `REVIEW_METHODS.md`, `REVIEW_RESULTS.md`, `REVIEW_FINDINGS.md`, notebook 05, and `results/review/`. The four figures are `review_reliability.png`, `review_confusions.png`, `review_shap.png`, and `review_permutation.png` under `results/figures/`.

The review includes 40 outer candidate fits, 100 base-estimator fits, and four selected research configurations. It uses nested grouped calibration, held-out-fold permutation importance, and exact grouped Shapley attributions with training-only backgrounds. Preserve the distinction between probability calibration and the recall-first selection rule: Bangladesh full selects raw despite better calibrated log loss, while Bangladesh reduced selects sigmoid despite worse log loss.

The final-evaluation recipes are frozen in `configs/final_evaluation_v1.json`; no test predictions or final all-development refits exist yet. The Bangladesh full/reduced comparison changes both model and feature set. Report class support for subgroup metrics and note the absent-class macro-F1 convention. Attributions are exploratory, with limited background/sample sizes, and do not establish clinical or causal measurement value. Individual cases and model files remain local.


## Phase 6 evidence (final held-out evaluation)

Use FINAL_METHODS.md, FINAL_RESULTS.md, FINAL_FINDINGS.md, MODEL_CARD.md,
notebook 06, and results/final/. Figures are final_metrics.png,
final_paired_differences.png, and final_confusions.png under results/figures/.
Earlier phase statements about unavailable test results describe their historical
status; this section supersedes them. Development results remain labeled as such.

Report paired differences as reduced minus full, with 95% duplicate-group
bootstrap intervals. Bangladesh reduced loses recall; Tanzania reduced gains
high-risk recall while misclassifying more low-risk records. Bangladesh full's
zero observed high-to-low errors and [0, 0] bootstrap interval do not establish
zero population risk. Neither dataset establishes clinical safety. Preserve
class denominators, unresolved units, participant-independence limitations,
and the fact that Bangladesh full/reduced also changes the model family.


## Phase 7 completed dashboard

See app/README.md for startup and artifact requirements, DASHBOARD_DEMO.md for
the five-minute demonstration, and results/figures/dashboard/ for reviewed
screenshots and browser verification. The interface separates development
summaries from held-out evidence and verifies aggregate provenance. All 58
tests and code-quality checks pass; browser coverage is documented in the demo.
Reports, slides, and submission-package checks remain deferred.
