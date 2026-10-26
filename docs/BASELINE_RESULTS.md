# Phase 3 development baseline results

Five-fold development CV only. Values are mean +/- fold standard deviation, not confidence intervals. No held-out test performance is reported.

| Dataset | Model | Macro-F1 | High-risk recall | High-to-low / true high |
| --- | --- | ---: | ---: | ---: |
| bangladesh | decision_tree | 0.8735 +/- 0.0370 | 0.7581 +/- 0.0553 | 0.0515 +/- 0.0133 |
| bangladesh | dummy | 0.1681 +/- 0.0002 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| bangladesh | logistic_regression | 0.5742 +/- 0.0217 | 0.4702 +/- 0.0340 | 0.2481 +/- 0.0414 |
| bangladesh | random_forest | 0.9905 +/- 0.0036 | 0.9845 +/- 0.0103 | 0.0025 +/- 0.0026 |
| bangladesh | xgboost | 0.9870 +/- 0.0052 | 0.9777 +/- 0.0169 | 0.0062 +/- 0.0090 |
| tanzania | decision_tree | 0.5805 +/- 0.0049 | 0.8925 +/- 0.0114 | 0.1075 +/- 0.0114 |
| tanzania | dummy | 0.3846 +/- 0.0001 | 1.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| tanzania | logistic_regression | 0.5627 +/- 0.0098 | 0.8947 +/- 0.0081 | 0.1053 +/- 0.0081 |
| tanzania | random_forest | 0.6141 +/- 0.0083 | 0.8301 +/- 0.0118 | 0.1699 +/- 0.0118 |
| tanzania | xgboost | 0.6111 +/- 0.0070 | 0.8571 +/- 0.0146 | 0.1429 +/- 0.0146 |

## Interpretation

- Random Forest has the highest full-feature macro-F1 for both datasets. This is not a final model selection under the safety-prioritized protocol.
- Tanzania: Random Forest improves class balance but misses more high-risk labels than Logistic Regression or the shallow Decision Tree. The dummy predicts every case high, giving perfect high-risk recall but poor macro-F1.
- Bangladesh: ensembles reproduce the recorded labels well. These results do not prove clinical validity or generalization to other settings. The dummy predicts mid risk, so zero high-to-low error does not mean high-risk detection is adequate.
- Dataset targets and populations differ; their scores are not directly comparable as a measure of clinical quality.
- No hyperparameter tuning, probability calibration, test evaluation, or final deployment refit has occurred.

## Evidence and artifacts

- Executed notebook: `notebooks/03_baseline_models.ipynb`.
- Full fold metrics, pooled confusion matrices, per-class metrics, and provenance: `results/baselines/`.
- Local fold models and record-level predictions remain ignored by Git.
- All 50 fits completed without convergence failure. Reloaded model probabilities matched their in-memory outputs.
- The notebook verifies that each out-of-fold file covers development records exactly once.
- Numerical probability drift is validated and normalized before log loss; see `BASELINE_METHODS.md`.

Next: Phase 4 resource-tier, measurement-ablation, and intermittent-missingness experiments on these same development folds.
