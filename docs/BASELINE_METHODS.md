# Phase 3 baseline methods

Scope: prespecified full-feature development cross-validation. No test performance, tuning, calibration, or resource-tier comparison is reported in this phase.

## Estimators and preprocessing

`configs/baselines_v1.json` was written before training. Compare majority-class Dummy, Logistic Regression (C=1, lbfgs, max_iter=2000), Decision Tree (depth 5, minimum leaf 5), Random Forest (200 trees, minimum leaf 2), and XGBoost (200 trees, depth 3, learning rate 0.1, full row/column sampling, histogram trees). These are modest fixed baseline settings, not tuned optima. Seeds are 20261026 plus fold number; ensembles run with one worker.

Each fold builds a new pipeline: an explicit measurement selector, median imputer with missingness indicators, a StandardScaler for Logistic Regression only, and the estimator. Imputation and scaling are fit on that fold's training records only. Entirely empty training columns are retained and filled with zero. Indicators are created only for measurements missing during fit; validation-only missingness is imputed but does not introduce new indicator columns. This behavior is explicit and may be examined in later robustness work.

Sources: [SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), [XGBoost Python API](https://xgboost.readthedocs.io/en/stable/python/python_api.html). Installed versions are pinned, and actual run versions are recorded in the output metadata.

## Partition and provenance safeguards

The loader verifies the protocol configuration hash and all prepared artifact hashes before selecting development records. It returns no held-out records to the training runner. Each model uses the same five development folds; runtime checks enforce group isolation, class/probability alignment, and exactly one out-of-fold prediction per development record. Predictions from each saved and reloaded pipeline are checked against its in-memory output.

The run metadata records settings, versions, OS/CPU, and hashes of the protocol, frozen summary, modeling configuration, and executed implementation. Code/configuration/aggregate-JSON fingerprints normalize CRLF to LF so identical Git checkouts verify on Windows and Linux. Source-data and prepared-artifact checksums remain byte-exact. Provenance paths use portable forward slashes.

## Metrics

`fold_metrics.csv` contains all 50 model-fold results. `summary.csv` reports arithmetic means and sample standard deviations across folds. Fold variation is not a confidence interval. `metrics.json` contains fold and pooled out-of-fold class supports, precision/recall/F1, confusion matrices, high-risk recall, high-to-low under-triage, high-to-mid errors where applicable, and log loss. Pooled values and fold averages may differ slightly.

Probabilities are checked for finiteness, nonnegativity, shape, and sums within 1e-6 of one, then normalized in float64 before log loss. This handles small float32 XGBoost rounding differences; invalid probabilities fail rather than being silently repaired. Undefined high-risk rates are null when true high support is zero. Other class metrics use zero_division=0 with explicit class supports.

Fit times, serialized pipeline bytes, and warm single-row prediction times are recorded per fold. Timing includes preprocessing and excludes loading/explanation time. Five warmups and 50 repeats give median and 95th-percentile latency. Host load affects wall-clock timings, so these values are preliminary engineering measurements.

## Artifacts and reproduction

```powershell
python -m pip install -r requirements-modeling.txt
python -m pip install -e .
python scripts/train_baselines.py
python scripts/run_eda.py --notebook notebooks/03_baseline_models.ipynb
```

- Shared aggregate outputs: `results/baselines/` and the Phase 3 notebook/plots.
- Local fold pipelines: `models/baseline_v1/` (50 files).
- Local out-of-fold predictions: `results/predictions/baseline_v1/` (10 files).
- Only load trusted, locally generated joblib files; never load model binaries from untrusted sources.
- Re-running the baseline script regenerates its named output files. Scientific settings/code are fingerprinted; timing measurements can change. Frozen Phase 2 partitions are never regenerated or overwritten by this script.

## Limits and next step

Full feature means Tanzania T3's six selected measurements and Bangladesh T4's eight measurements. The uncertain unit scales, retrospective target definitions, and absence of verified participant/site/time linkage still limit interpretation. The high Bangladesh scores must not be treated as proof of clinical safety.

Phase 4 will test reduced tiers and measurement availability. Final selection under the protocol requires the broader comparison; the highest full-feature macro-F1 is only one result. No final deployment pipeline or model recommendation has been issued.
