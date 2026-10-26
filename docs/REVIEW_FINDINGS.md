# Phase 5 findings and interpretation

The completed development review contains 40 outer candidate fits, including 100 base-estimator fits with nested calibration, plus explanations for four selected configurations across five folds. All raw reruns reproduce Phase 4 predictions. `REVIEW_RESULTS.md` contains generated tables, notebook 05 contains plots and validation checks, and `REVIEW_METHODS.md` records the design frozen before the run.

## Calibration is not uniformly beneficial

Bangladesh full-feature Random Forest improves mean log loss from 0.0821 to 0.0458 and high-risk Brier from 0.0127 to 0.0064 after sigmoid calibration. High-risk recall and severe under-triage are unchanged, and macro-F1 ties after the prespecified six-decimal rounding. The fixed ranking therefore selects the smaller **raw** pipeline. This is a consequence of the prior selection rule, not a claim that raw probabilities are better calibrated. The improved probability scores of the unselected sigmoid version remain published.

For Bangladesh reduced T3 XGBoost, calibration raises mean high-risk recall from 0.8269 to 0.8412 and slightly reduces high-to-low error, but lowers macro-F1 from 0.9059 to 0.9045 and worsens log loss from 0.2135 to 0.2247. The recall-first rule selects sigmoid despite the worse probability scores. It would be incorrect to summarize this as a general calibration improvement.

For Tanzania, calibration produces small recall increases. Selected full T3 Logistic Regression has mean macro-F1 0.5592 and high-risk recall 0.8970; selected reduced T1 has 0.5464 and 0.9181. Full-tier log loss changes by less than 0.0001. The reduced configuration catches more recorded high-risk labels while producing more false-high predictions: pooled OOF matrices show 2,065 of 2,645 true-low records predicted high for reduced T1, versus 1,979 for full T3. High recall alone does not establish useful or safe stratification.

## Frozen research comparisons

| Dataset | Full configuration | Reduced configuration |
| --- | --- | --- |
| Tanzania | T3 Logistic Regression + sigmoid | T1 Logistic Regression + sigmoid |
| Bangladesh | T4 Random Forest, raw | T3 XGBoost + sigmoid |

`configs/final_evaluation_v1.json` freezes the recipes, parameters, class order, refit and inner-calibration seeds, argmax prediction rule, provenance, and 1,000 paired duplicate-group bootstrap resamples for the later test phase. No confidence threshold or abstention policy is introduced. No final refit or test prediction has occurred.

These are development-selected research comparisons, not certified screening models. The Bangladesh comparison changes model family as well as measurement availability; its eventual full-versus-reduced difference must not be attributed solely to laboratory removal. Phase 4's same-model tier comparisons remain the controlled measurement-availability evidence. Site/time generalization and proven patient independence remain unavailable.

## Explanations and stability

Grouped permutation importance identifies blood pressure as the largest macro-F1 dependency for both selected Bangladesh configurations (mean drops approximately 0.312 and 0.307). Pulse has the largest drop for both Tanzania configurations (approximately 0.058 and 0.084). Permuting a measurement group perturbs a fixed model; this differs from retraining without the group in Phase 4. Correlation and off-distribution combinations limit interpretation.

Grouped SHAP describes high-risk probability from the complete selected pipeline. The repository computes exact coalition sums for the measurement-group game, using sampled training-only backgrounds. It does not use the SHAP package, TreeSHAP, or claim individual-feature attribution for the two BP columns. All local-additivity checks passed; the maximum recorded error was approximately 2.22e-16.

Exact summation does not eliminate reference-sampling uncertainty. Mean rank correlation across the two backgrounds is 0.814 for Bangladesh full and 0.700 for Bangladesh reduced, with minima of 0.393 and 0.100. Tanzania means are 0.880 and 0.900. These small samples (12 random validation records per fold and 16 training-background records per seed) support exploratory interpretation, not a stable population importance ranking. Error-selected cases are excluded from the global summary.

## Error patterns and subgroup caveats

Selected Tanzania reduced T1 has pooled high-risk recall 0.9985 among 4,903 records with no native missing values in its three-feature schema, but 0.6928 among 2,150 records with at least one native missing value. This is an observational association in this dataset, not the causal effect of missing measurements; the groups differ in their observed records and label composition. The complete-record macro-F1 is only 0.4008, again showing the limitation of reading recall alone.

Bangladesh's native-missingness subgroup contains only 12 development records, so its rates are suppressed. Age-subgroup macro-F1 retains the full dataset class set with absent-class F1 set to zero: for example, a subgroup with no observations of one class can score below one despite zero classification errors. Notebook 05 displays class support to prevent interpreting that artifact as poor performance on observed cases. These descriptive strata do not establish clinical thresholds or demographic fairness.

Correct-high, high-to-low, and lowest-confidence cases were inspected computationally through fold-local explanations. Individual IDs, values, probabilities, and attributions remain in Git-ignored files. Public case summaries aggregate across folds and suppress means when fewer than three examples exist. The lowest-confidence case is an illustration, not a deployable rejection rule.

## Remaining work

The next phase is the frozen held-out evaluation, followed by a research-only prototype and final reproducibility/submission review. The planned small tuning extension was not run: fixed Phase 3 parameters isolate calibration and preserve the staged comparison. Any new tuning would require a new declared budget and renewed development selection before looking at test outcomes. Report and slide authors should label all current evidence as development results and retain the source-unit, label-provenance, and population limitations.
