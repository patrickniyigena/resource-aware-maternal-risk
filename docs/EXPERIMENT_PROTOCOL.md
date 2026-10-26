# Experiment protocol v1.0

Status: frozen cohort, input schema, and partition design. Phases 3-5 development experiments are complete; see `BASELINE_METHODS.md`, `BASELINE_RESULTS.md`, `RESOURCE_METHODS.md`, and `RESOURCE_RESULTS.md`. No test evaluation has occurred. Configuration: `configs/protocol_v1.json`. Aggregate provenance and split checksums: `results/protocol/v1_summary.json`. This is an internally prespecified course-project protocol, not a clinical protocol or external preregistration.

## 1. Research tasks and scope amendments

- Tanzania: predict the recorded binary `Risk` label (low=0, high=1) using age and first-visit measurements. This is retrospective label classification. Label timing/construction is unresolved, so do not claim forecasting of future outcomes or clinical validation.
- Bangladesh: predict recorded `Status` (low risk=0, mid risk=1, high risk=2) using the eight supplied measurements after the paper's cohort exclusions.
- Analyze datasets independently. Do not pool classes, invent a Tanzania middle class, or claim external validation across datasets.
- Tanzania's full comparator is the selected six-measurement set below, not all 683 fields. This deliberately narrows the proposal's unspecified full-feature scope. Anthropometry and hemoglobin are deferred because they need additional validity/timing decisions. A future extension needs a new protocol version.

## 2. Sources, identity, and units

Keep both proposal-cited version 1 source files immutable and validate their manifest checksums before preparation. Source names/IDs are never features. Records are ordered lexicographically by their string source ID before saving; feature-table row i aligns with split-manifest row i. Verify artifact hashes before training and select features by the tier's explicit names.

Uncertain fields use `_source` names: Tanzania temperature and glucose, Bangladesh glucose and HbA1c. Keep their numeric values on the source scale for within-dataset experiments. Do not silently convert, relabel them with confirmed clinical units, merge them across datasets, or expose them as clinically interpreted prototype inputs until units are established. Bangladesh temperature retains its source Fahrenheit scale. Blood-pressure units are mmHg per source documentation. Pulse units are beats/minute.

Tanzania's label provenance remains unresolved. Bangladesh's paper describes expert validation, but this does not independently establish the label-generation rule or prospective outcomes. These limitations constrain interpretation; they do not prevent a clearly labeled retrospective experiment.

## 3. Eligibility and fixed preparation rules

Rules are prespecified, deterministic, and not learned from data partitions:

1. Fail on missing/unrecognized labels or missing/duplicate record IDs.
2. Bangladesh: exclude a record if age >100, temperature outside [95,105] F, or diastolic BP <50, following the paper's exclusions. Store the excluded IDs and rule names locally. This retains 6,058 of 6,103 records. [Source paper](https://doi.org/10.1186/s12911-026-03343-1)
3. Tanzania: retain all 8,817 records. Nonnumeric selected measurements become missing. A categorical glucose result such as `negative` is not a numeric concentration.
4. Parse Tanzania first-visit BP only as a complete numeric systolic/diastolic pair, with optional surrounding whitespace; do not guess corrections for malformed strings.
5. For both datasets, mark nonfinite/nonpositive numeric values missing. Mark age >100 missing (Tanzania's 121-year entry). These are basic data-consistency screens, not comprehensive clinical plausibility validation.
6. If systolic <= diastolic, mark both pressure fields missing; do not swap or manually repair them. This flags eight Tanzania pairs and 19 Bangladesh pairs. The Bangladesh preparation therefore contains missing BP values despite the original CSV having no blanks. Retain those rows for all tiers.
7. Preserve other numeric extremes; do not infer additional clinical cutoffs from the held-out cohort. Do not round, winsorize, interpolate, or impute in this phase.

The pressure check is an explicit departure from paper-only filtering. In development-stage robustness analysis, compare it against retaining the source pressures on the same row partitions. Report the chosen primary rule and the sensitivity findings without selecting a rule from test performance. Anthropometry/Hb anomalies are excluded from Tanzania's v1 feature scope rather than silently corrected.

## 4. Measurement tiers

| Dataset | Tier | Measurements |
| --- | --- | --- |
| Tanzania | T0 | Age |
| Tanzania | T1 | T0 + source-scale first-visit temperature + pulse |
| Tanzania | T2 | T1 + first-visit systolic/diastolic BP |
| Tanzania | T3 (full selected set) | T2 + source-scale numeric first-visit glucose |
| Bangladesh | T0 | Age |
| Bangladesh | T1 | T0 + temperature F + pulse |
| Bangladesh | T2 | T1 + systolic/diastolic BP |
| Bangladesh | T3 | T2 + BMI |
| Bangladesh | T4 (full set) | T3 + source-scale HbA1c and fasting glucose |

These tiers are research scenarios, not cost estimates or a validated local acquisition workflow. Tanzania T3 and Bangladesh T3 mean different things. Keep cohort membership and partition assignments fixed across tiers. Treat BP as a paired measurement group. Exclude future visits, delivery outcomes, postpartum data, treatment/actions, derived high-BP flags, dates, and identifiers from model inputs via the allowlist.

## 5. Duplicate handling and frozen partitions

- Fingerprint every original nonidentifier, nontarget column to group full raw feature copies. Retain duplicates with a shared group rather than discarding records. Grouping is independent of labels; identical features with conflicting labels stay together.
- Future Tanzania fields are used only to recognize complete duplicate copies, never as model predictors. Do not group unrelated records merely because their reduced-tier features match.
- Unique source IDs are not proof of independent patients. There is no reliable patient linkage, site identifier, or observation timestamp for stronger patient/site/time validation. Describe these as duplicate-group-held-out record splits, not proven patient-independent validation.
- `StratifiedGroupKFold`: five outer folds, shuffled with seed 20261026; reserve fold 0 as test, without choosing among seeds or inspecting performance. Approximately 80% remains development.
- Within development, assign five validation folds with seed 20261027 and the same groups. For CV fold k, train on other development folds and validate on k. Test rows have cv_fold=-1 and never participate in tuning.
- Runtime checks require all classes in every partition/fold, unique record IDs, and no duplicate group crossing test or CV boundaries.

| Dataset | Development | Test | Total eligible |
| --- | ---: | ---: | ---: |
| Tanzania | 7,053 | 1,764 | 8,817 |
| Bangladesh | 4,846 | 1,212 | 6,058 |

Source: [scikit-learn grouped stratification documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html). The implementation pins scikit-learn 1.8.0. Stratification is approximate under group constraints; exact class counts are in the aggregate summary.

## 6. Phase 3 training rules

Build pipelines inside each training fold: median imputation plus missingness indicators, scaling for Logistic Regression only, then the estimator. Retain fully missing columns with a documented constant fallback supported by the imputer; never compute medians from validation/test records. Structural tier removal happens before imputation, so absent measurements cannot be restored by a full-feature pipeline.

Start with a majority-class dummy, Logistic Regression, Decision Tree, Random Forest, and XGBoost. Use deterministic seeds and record software versions. First establish default/simple baselines. Define a small equal-budget parameter search in a separate modeling configuration before running it; no search or model fitting is implemented in Phase 2. Class weighting, if compared, is chosen only on development folds. No oversampling before partitions.

For model selection per dataset, first require mean development macro-F1 to exceed the majority baseline by at least 0.01 (an engineering screening margin, not a clinical threshold). Among eligible configurations, prioritize higher mean high-risk recall, then lower severe under-triage, then higher macro-F1, then smaller serialized pipeline size. Round metrics to six decimals for deterministic ties; remaining ties use the configuration name. If none qualify, report that outcome and do not recommend a screening model. Publish the full trade-off table, not only the winner.

Calibration uses nested development-only splits. Do not invent a confidence or abstention threshold until its development coverage/error trade-off is evaluated. Any later policy amendment must be documented before final test evaluation.

## 7. Metrics and uncertainty

Let C[true,predicted] be the confusion matrix and N_high the true-high support.

- Macro-F1 across the dataset's full class set, plus per-class precision/recall/F1 and support.
- High-risk recall = C[high,high] / N_high.
- Severe under-triage = C[high,low] / N_high. Tanzania's binary value equals its high-risk false-negative rate; it is not directly equivalent to Bangladesh's three-class severity measure.
- Bangladesh also reports C[high,mid] / N_high.
- No high-risk examples means undefined recall/under-triage, not zero. Report raw and row-normalized confusion matrices and explicit denominators.
- Calibration: multiclass log loss and high-risk reliability plots. Save class order with probabilities.
- During development, report fold variability. For final prespecified held-out comparisons, use 1,000 paired bootstrap samples of duplicate groups for uncertainty; resample the same groups across tier comparisons. Report undefined bootstrap replicates rather than hiding them.
- Report pipeline size, single-record preprocessing-plus-inference latency, hardware, warmup, repeat count, median and tail latency. Explanation time is separate.

## 8. Resource experiments and interpretation

After full-feature baselines, retrain all models on each structural tier. Run leave-one-group-out comparisons and separate laboratory additions to distinguish tier ordering from measurement contribution.

For intermittent missingness use 0%, 25%, 50%, and 75% random masks on observed cells, with seeds 11, 22, and 33. Preserve original missing entries and share masks across compared estimators. Document training-plus-validation missingness versus validation-only missingness as separate experiments. Never mask labels or use true labels to choose masks. These simulations do not model real access mechanisms. Implement and freeze detailed masking configuration before execution.

Analyze SHAP and permutation importance with training-only background data and explicit class/output definitions. Explanations are model attributions, not causal or clinical evidence. Keep all exploratory error analysis within development until models/policies are frozen. The test set is for final evaluation, not iterative troubleshooting of scientific choices.

## 9. Artifacts and reproduction

```powershell
python -m pip install -r requirements-modeling.txt
python -m pip install -e .
python scripts/prepare_data.py
python scripts/run_eda.py --notebook notebooks/02_preparation_and_splits.ipynb
```

Use the project virtual environment. Raw records stay unchanged. Prepared features/exclusion logs are local under `data/processed/v1/`; local IDs, encoded labels, group hashes, and split assignments are in `data/splits/v1/`. Only aggregate counts, schema, and checksums are tracked. Repeated runs verify byte-identical outputs; mismatches fail instead of overwriting frozen files. Future protocol changes need a new version and new artifact paths, plus a documented reason.

## 10. Remaining limits

Units and label provenance are constrained and documented, not independently resolved. No clinical deployment claim is supported. Site/time/patient linkage validation is unavailable. Scope and thresholds may require instructor review, but no external approval is presumed. Phase 3 baselines and Phase 4 resource experiments are complete. Phase 5 calibration, explanations, and research recipe selection are also complete. Final test predictions remain future work.

### Portable text provenance

Configuration SHA-256 normalizes CRLF to LF. Raw files and prepared CSV artifacts retain byte-exact checksums. The configuration fingerprint was migrated to this policy after checking every frozen artifact; cohort rows, labels, folds, and their checksums are unchanged.

### Phase 4 implementation

`RESOURCE_METHODS.md` freezes the detailed group-aware masking design, shortlist rule, and BP sensitivity. Blood-pressure columns share masks; rates and seeds follow section 8. All 1,030 development fold fits and the executed analysis notebook are verified. No cohort, split, or primary cleaning rule changed. See `RESOURCE_FINDINGS.md` for interpretation.

### Phase 5 completion

`REVIEW_METHODS.md` freezes the nested sigmoid calibration and grouped explanation design. Raw and calibrated candidates were compared using only development folds. The selected full/reduced recipes, fixed parameters, seed policy, argmax policy, and paired-bootstrap count are recorded in `configs/final_evaluation_v1.json`. See `REVIEW_FINDINGS.md` for cases where the recall-first rule favors worse probability scores. No test evaluation has occurred. No additional hyperparameter search was run; future tuning would require explicit revision before final evaluation.
