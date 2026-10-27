# Model card: frozen maternal-risk research recipes

## Intended use

AI4E course research and an educational local demonstration. The models predict
source-dataset risk labels. They are not validated for patient care, screening,
triage decisions, or prospective use. No clinical deployment is intended.

## Models and inputs

Exact parameters, ordered inputs, seeds, and class encodings are in
`configs/final_evaluation_v1.json`. All artifacts include measurement selection,
training-fitted median imputation, missingness indicators, and the classifier;
logistic regression also standardizes. Sigmoid models include their calibrator.

| Dataset | Full recipe | Reduced recipe | Labels |
|---|---|---|---|
| Bangladesh | T4 random forest, raw | T3 XGBoost, sigmoid | 0 low, 1 mid, 2 high |
| Tanzania | T3 logistic regression, sigmoid | T1 logistic regression, sigmoid | 0 low, 1 high |

Bangladesh reduced retains age, temperature (F), pulse, paired blood pressure,
and BMI; full also includes glucose and HbA1c in unresolved source units.
Tanzania reduced retains age, temperature in source units, and pulse; full
also includes paired blood pressure and glucose in source units. Consult the
data dictionary and preprocessing protocol before interpreting any inputs.

## Training and evaluation

Version 1 source datasets and checksums are documented in `data/README.md`.
Training uses 4,846 Bangladesh and 7,053 Tanzania development records, with
selection on grouped development folds. Final sigmoid fitting uses grouped
three-fold out-of-fold predictions before refitting the base model on all
development rows. Duplicate groups remain isolated from the held-out partition.

Final evaluation uses 1,212 Bangladesh and 1,764 Tanzania records.
`FINAL_RESULTS.md` contains exact metrics and conditional bootstrap intervals;
`FINAL_FINDINGS.md` explains the trade-offs and limitations. The Bangladesh
reduced recipe loses high-risk recall; Tanzania predictions have weak low-risk
recall despite high high-risk recall. Observed zero severe errors for Bangladesh
full do not establish zero population risk.

## Artifacts and reproduction

Run `python scripts/evaluate_final.py` after reproducing the earlier phases.
Completed runs verify saved outputs without retraining. Local artifacts are
`models/final_v1/{dataset}_{full|reduced}.joblib`, with adjacent JSON recipes and
training counts. Environment versions and hashes are in
`results/final/metadata.json`. Load only trusted joblib files. Model binaries
and individual predictions are Git-ignored; the repository shares aggregates.

## Limitations and ownership

No external or prospective validation, confirmed patient linkage, demonstrated
clinical utility, or target-device benchmark. Label provenance, some units,
and prediction-time availability remain unresolved. Group bootstrap intervals
exclude selection/training uncertainty. Background-sensitive explanations are
exploratory and noncausal. Dataset-specific models and labels are not
interchangeable. The project owner maintains the technical pipeline; the team
prepares the course report and presentation. Local dashboard validation is complete; final submission review remains pending.

The dashboard supports all four frozen recipes, verifies model and aggregate
fingerprints, labels unresolved source units, and handles missing measurements
through saved preprocessing. It stores no entered values on disk. Grouped
interpretation describes development evidence rather than an individual input.
See DASHBOARD_DEMO.md for the verified demonstration and browser scope.
