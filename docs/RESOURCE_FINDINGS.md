# Phase 4 interpretation and limits

Use `RESOURCE_RESULTS.md` for generated numeric tables, notebook 04 for the complete comparison and figures, and `RESOURCE_METHODS.md` for the design. These findings describe development-fold prediction of recorded labels. They do not establish clinical safety or a final deployable model.

## Structural availability

For Tanzania, Random Forest's tier T2 (age, temperature, pulse, and paired BP) has mean macro-F1 0.6144 and high-risk recall 0.8308, compared with 0.6141 and 0.8301 for the full T3 tier that adds numeric glucose. This is a tiny descriptive difference, not demonstrated superiority or statistical equivalence. Numeric glucose is already missing for about 94.4% of Tanzania development records under the frozen parsing rules, which limits this dataset's evidence about obtaining that measurement.

For the same Tanzania model, removing blood pressure reduces macro-F1 to 0.6000 and high-risk recall to 0.7852. Removing pulse reduces macro-F1 to 0.5890. Removing age slightly improves macro-F1 but lowers high-risk recall, illustrating why neither a single score nor feature count determines the final choice. The age-only tier largely predicts high risk: its near-perfect recall accompanies macro-F1 around the majority baseline and should not be interpreted as adequate stratification.

For Bangladesh, Random Forest's non-laboratory T3 tier has mean macro-F1 0.8737 and high-risk recall 0.8176, compared with 0.9905 and 0.9845 for full T4. Adding fasting glucose alone to T3 yields macro-F1 0.9246; adding HbA1c alone yields 0.9393. Both assays together give the largest score among those three additions. These comparisons concern this recorded label task, not causal measurement value, monetary cost, or prospective clinical benefit.

The Random Forest examples connect to the strongest full-feature macro-F1 model in Phase 3; they are not the final recall-prioritized selection. Notebook 04 and the aggregate CSVs retain every model, including the majority baseline. Tanzania and Bangladesh have different class definitions and source fields, so a score difference across datasets is not a comparison of clinical quality.

## Intermittent missingness

At 75% additional group masking in validation only, Bangladesh Random Forest's mean high-risk recall falls from 0.9845 to 0.3339, and high-to-low errors rise from 0.0025 to 0.4047 of true-high records. Training with the same masking scheme improves these values to 0.5966 recall and 0.1960 high-to-low error, but macro-F1 remains 0.5941 versus the original 0.9905. Matching the simulated training missingness helps under this simulation; it does not recover full-information performance or validate real access conditions.

Tanzania demonstrates a different trade-off. With 75% validation-only masking, Logistic Regression's recall drops from 0.8947 to 0.2415. When both training and validation are masked, recall rises to 0.9834 while macro-F1 falls to 0.4021, close to the majority reference of 0.3846. Decision Tree shows the same pattern: recall 0.9672 with macro-F1 0.4153 under training-plus-validation masking. The combination is consistent with a strong tendency toward the majority high-risk label, not broadly improved class discrimination. These comparisons show why recall must be read together with class balance and confusion matrices.

The means at nonzero rates average seeds within each fold first. The plotted standard deviations are fold variability, not confidence intervals. Missingness effects differ by model and masking mode; no one simulation establishes a clinically safe missing-data policy.

## Cleaning sensitivity

The paired sensitivity table reports what happens when positive finite reversed/equal source BP pairs are retained. The primary rule still sets those pairs to missing. No cohort membership or frozen split changes, and the sensitivity results do not select a different preparation rule.

## Interpretation boundaries

- Native missingness and additional random masking are separate. Masks do not represent actual facility access, clinician decisions, or informative missingness mechanisms.
- Label construction and some measurement units remain unresolved as described in the data audit. Strong Bangladesh label reproduction is not independent clinical validation.
- Duplicate grouping prevents exact raw-feature copies from crossing partitions; it does not establish patient independence or site/time generalization.
- Fold standard deviations describe development variability. No significance claim or final held-out confidence interval is made here.
- Estimator parameters are fixed at Phase 3 settings. Calibration, explanation/error analysis, any explicitly budgeted tuning, and final selection remain subsequent development work. The test partitions remain reserved for the later frozen evaluation.
