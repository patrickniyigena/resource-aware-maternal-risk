# Phase 4 availability experiment methods

Frozen before execution on 26 October 2026. Configuration: `configs/resources_v1.json`; estimator parameters remain those of `configs/baselines_v1.json`. This phase performs no tuning, calibration, final model selection, or held-out test evaluation.

## Comparisons and scope

All five model families are retrained on every frozen structural tier, every full-set leave-one-measurement-group-out schema, and individual laboratory additions to the non-laboratory set. Blood pressure is always a paired group. Tanzania has one laboratory group, so its glucose addition intentionally repeats its full tier. Bangladesh adds glucose and HbA1c separately to T3. Schema aliases use the same estimator seeds, making their predictions checkable for equality. Age is included in the group-removal comparisons.

The primary cleaning rule remains unchanged. A full-feature sensitivity arm restores finite, positive source blood-pressure pairs with systolic <= diastolic on the same development IDs. All other parsing and cohort rules remain intact. Frozen prepared files are never overwritten, and raw checksums are verified. The sensitivity does not select a replacement cleaning rule.

The resource experiments use the exact Phase 3 model parameters, fold seeds, labels, development rows, and duplicate-group partitions. All imputation and Logistic Regression scaling are fitted within the training fold. Structural removal is applied by an explicit feature selector before imputation. Metrics retain the frozen class order and denominators.

## Missingness design

The shortlist contains up to two full-feature model families per dataset selected solely from the Phase 3 summary: require mean macro-F1 >= majority baseline + 0.01, then rank high-risk recall descending, severe under-triage ascending, macro-F1 descending, serialized size ascending, and model name. Metrics are rounded to six decimals for ties. No eligible model means no missingness shortlist; there is no invented fallback.

Use rates 0%, 25%, 50%, and 75% and mask seeds 11, 22, and 33. At each nonzero rate, run both:

- **Validation only:** train on the original development training fold and mask its validation fold.
- **Training and validation:** apply the same mask-generation scheme to both training and validation rows, fitting imputation only on the masked training fold.

Zero additional masking is one shared reference, not six pseudo-replicates. It preserves original missingness. Each nonzero condition has three mask replicates. Uniform draws depend only on mask seed, measurement-group name, and frozen development row order. The same draws are reused across estimators, folds, rates, and modes. Thus masks are nested across rates, and validation masks match across modes. Labels never enter masking. Each group/row draw is independent; both BP columns share the draw. This is a documented group-aware refinement of the protocol's cell-mask wording. Age can also be masked. Existing NaNs are never replaced with values.

The requested rate is a Bernoulli probability, not an exact missing-cell fraction. Aggregate fold tables record originally observed validation cells and newly masked training/validation cells. These are random availability simulations, not estimates of real access barriers or causal effects. Native Tanzania missingness is described separately in the Phase 1/2 audits; synthetic masking adds missingness to observed entries only.

## Outputs and interpretation

The planned run has 206 model/scenario comparisons and 1,030 fold fits, assuming both datasets have two eligible models. The script records actual shortlists, scenarios, and fit counts.

`results/resources/` includes fold metrics, scenario summaries, per-fold and pooled confusion matrices, per-class scores, paired differences from the same model's full tier, missingness summaries, and hashes for inputs, code, and outputs. Positive delta macro-F1/recall means an increase; positive delta under-triage/log loss means worse performance. Pooled OOF metrics are distinct from mean fold metrics.

For each seed-specific condition, report the mean and sample standard deviation across five folds. Missingness curves average seeds **within each fold first**, then report the mean and sample SD across five folds. Mask replicates are not independent patient cohorts. SD bars describe variability, not confidence intervals. Final paired group bootstrap intervals remain reserved for the later held-out evaluation.

Each complete pipeline is serialized in memory to measure size and reload-checked. Measure single-record preprocessing plus probability prediction after five warmups, with 50 repetitions; report median and 95th-percentile latency on the stated host. Sizes/timings are research measurements, not equipment prices or deployment benchmarks. Fold pipelines are regenerated from configuration rather than storing hundreds of large files. Local OOF CSVs retain record IDs and probabilities for audit; they remain Git-ignored. Share only aggregate tables and figures.

The Phase 4 notebook verifies input/code/output provenance before plotting, checks local OOF coverage and exact full-tier agreement with Phase 3, and produces tier, ablation, and missingness figures. Findings are retrospective label-classification evidence; no clinically safe tier or final model is declared.

## Reproduction

```powershell
python scripts/run_resource_experiments.py
python scripts/run_eda.py --notebook notebooks/04_resource_experiments.ipynb
```

Use the existing project virtual environment and prepared frozen data. Successful runs write `run_metadata.json` last. Hash verification rejects incomplete or changed results. Configuration and code hashes normalize CRLF to LF; raw and prepared artifacts remain byte-exact.
