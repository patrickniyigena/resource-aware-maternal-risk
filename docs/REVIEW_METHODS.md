# Phase 5 development review methods

Frozen before execution on 26 October 2026. Machine-readable design: `configs/review_v1.json`. Source parameters and prepared partitions remain unchanged.

## Scope and shortlist

From the verified Phase 4 structural-tier table, separately select the leading full-tier and reduced-tier configurations per dataset using the existing rule: mean macro-F1 >= majority + 0.01, then high-risk recall descending, severe under-triage ascending, macro-F1 descending, pipeline size ascending, and configuration name. Round metric ties to six decimals. Exclude ablations and simulated masks from this availability shortlist.

This yields Tanzania T3 Logistic Regression (full) and T1 Logistic Regression (reduced), and Bangladesh T4 Random Forest (full) and T3 XGBoost (reduced). All previous tier trade-offs remain published. The shortlist is development-selected; subsequent development scores are not an unbiased estimate of the entire selection process. Independent held-out testing remains deferred until choices are frozen.

No new hyperparameter search is included in this phase. We retain Phase 3 parameters to isolate calibration effects. The roadmap's optional small tuning extension is not claimed complete; it would require a separately frozen budget and renewed selection before final testing. No class-weight search, oversampling, or clinical threshold is introduced.

## Nested calibration

Evaluate raw and sigmoid-calibrated versions of each candidate on the same five outer development folds. Within each outer training partition, create three StratifiedGroupKFold splits with seed 20261026 + 100 + outer_fold. Check complete class coverage and duplicate-group isolation. Every imputer/scaler is inside the inner-fold pipeline. `CalibratedClassifierCV(method="sigmoid", ensemble=False)` fits the sigmoid from inner out-of-fold scores, then fits the base pipeline on all outer-training rows. The outer validation fold participates in neither fit. Raw fits use the original model seed plus outer_fold and must reproduce Phase 4 predictions.

Multiclass calibration uses normalized one-versus-rest sigmoid probabilities. Calibration can change argmax predictions and does not guarantee improved calibration or discrimination. Compare log loss, multiclass Brier (mean summed squared class errors, range 0-2), high-versus-rest Brier (range 0-1), fixed ten-bin high-risk reliability, and the original classification metrics. Empty reliability bins remain explicit with undefined means. Save pooled OOF diagnostics separately from fold mean/sample-SD summaries.

Reference: [scikit-learn 1.8 calibration API](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).

## Selection and final-evaluation preparation

Within each dataset's full/reduced shortlist stratum, rank raw versus sigmoid using the same macro-F1 eligibility and recall-first rule above. Log loss and Brier scores are reported even when that rule favors a candidate with worse probability scores; calibration quality is not silently substituted for the agreed selection rule. No qualifying candidate means no selection. Freeze selected recipes, data/configuration fingerprints, class order, and refit/calibration seeds for later full-versus-reduced held-out comparison. This is a research selection rule, not a clinical acceptance threshold.

No confidence-based abstention is selected. Predictions use argmax. The lowest maximum-probability validation example is an exploratory uncertain case, not a deployable rejection rule. Held-out evaluation remains a separate later phase with the previously specified 1,000 paired duplicate-group bootstrap samples.

## Explanations and stability

Explain each selected full/reduced configuration in all five outer folds, using its saved fold estimator. Compute grouped permutation importance on that fold's validation rows with five shuffles per measurement group. BP columns move together; native missing entries move with measurements. Report F1/recall drops and log-loss/under-triage increases. Shuffling correlated groups can create implausible records; importance is neither causal nor a direct acquisition benefit.

Compute exact grouped interventional Shapley (SHAP) values on **high-risk probability** from the complete pipeline, including calibration when selected. The repository implements full coalition enumeration directly, not the SHAP package or TreeSHAP. Players are measurement groups, including paired BP. Missing groups are replaced by empirical training-background rows; original NaNs pass through the training-fitted pipeline. For M groups, enumerate all 2^M coalitions and weight each marginal contribution by 1 / (M * choose(M-1, coalition size)). Verify base value + summed attributions equals the prediction.

For each fold, explain 12 random validation records (seed + fold, chosen without labels) against 16 random outer-training background records. Repeat with background seeds 11 and 22 plus fold on the same explained records. Record between-background differences and rank agreement, and show variation across folds and tiers. These small empirical backgrounds and samples bound computation; exact coalition summation does not remove background-sampling uncertainty. The global summary uses only the random sample, never error-selected cases. These are group-game attributions, not individual-feature or hierarchical Owen values.

Reference: [SHAP exact-enumeration explanation](https://shap.readthedocs.io/en/stable/example_notebooks/api_examples/explainers/Exact.html). Our grouped implementation is tested using analytic additive/interaction games, additivity, and paired-measurement behavior.

Separately explain one correct-high, one high-to-low error (when present), and the lowest-confidence case per fold. Store individual feature values, IDs, predictions, and attributions locally under ignored paths only. Public case summaries aggregate attribution patterns across folds and report how many cases exist; attribution means are suppressed when fewer than three cases are available. Do not substitute error-selected cases for global feature importance.

## Error analysis and artifacts

Report pooled OOF error counts and per-class metrics. Exploratory subgroups are age <20, 20-34, >=35, or unknown, and native missingness none/any in the selected schema. These are descriptive strata, not validated clinical cutoffs. Publish subgroup support and error counts; suppress subgroup rates when fewer than 30 records, and high-risk rates when fewer than 10 true-high records. No site/time analysis is possible from validated inputs.

Keep record-level predictions, inner split manifests, background/sample IDs, case records, and fold estimators local. Publish aggregates, reliability curves, selection rationale, explanation summaries, and provenance. Measure full-pipeline size and single-record prediction latency with five warmups and 50 repeats; measure explanation time separately. All uncertainty at this stage is descriptive fold/seed variation, not final-test confidence intervals. No raw source or frozen preparation artifacts are modified.
