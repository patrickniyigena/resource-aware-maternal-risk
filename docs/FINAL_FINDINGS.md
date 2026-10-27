# Final evaluation findings

Phase 6 is complete. Methods and executable evaluation code were committed as
`a440723` before the held-out evaluation. Four previously selected recipes were
refitted on development data, saved and reload-checked before test predictions.
No recipes, decision thresholds, or feature sets changed after viewing results.
See [generated tables](FINAL_RESULTS.md), [methods](FINAL_METHODS.md), and
[notebook 06](../notebooks/06_final_evaluation.ipynb).

## Bangladesh: reduced measurements lose discrimination

On 1,212 test records (404 high risk), the full T4 random forest has macro F1
0.9902 and high-risk recall 0.9728. The reduced T3 sigmoid XGBoost recipe has
macro F1 0.8956 and recall 0.8193. The paired recall difference is -15.35
percentage points (95% duplicate-group interval -19.13 to -11.97 points).
The macro-F1 difference is -0.0946 [-0.1120, -0.0789].

The full recipe sends 11 high-risk records to mid and none to low; the reduced
recipe sends 67 to mid and 6 to low. Its severe under-triage rate is 1.49%.
The full recipe's zero observed high-to-low errors yields a degenerate [0, 0]
nonparametric bootstrap interval. This cannot establish a zero population error
rate: resampling cannot create an error absent from this sample.

This comparison changes both model family and measurements; it is not a pure
causal estimate of the value of laboratory testing. Source label provenance
and participant independence remain unresolved despite strong label prediction.

## Tanzania: recall increases alongside more low-to-high errors

On 1,764 test records (1,102 high risk), the full T3 sigmoid logistic regression
has macro F1 0.5475 and recall 0.9047. Reduced T1 (age, temperature, pulse) has
macro F1 0.5367 and recall 0.9338. The paired recall difference is +2.90
percentage points [1.83, 4.00]. The macro-F1 difference is -0.0108
[-0.0249, 0.0020]; this interval crosses zero and does not establish equivalence.

Reduced T1 misses 73 high-risk records versus 105 for full T3, but classifies
532 of 662 low-risk records as high, versus 510 for full T3. Low-risk recall
is only 19.6% versus 23.0%. Log loss worsens by 0.0109 [0.0033, 0.0180], and
high-risk Brier worsens by 0.0051 [0.0019, 0.0082]. Higher high-risk recall
therefore does not mean better overall performance or demonstrated safety.

## Resource and uncertainty limits

Serialized Bangladesh full/reduced pipelines occupy about 6.25 MB / 0.71 MB;
Tanzania pipelines about 0.174 MB each (decimal units). Timing is reported in
`results/final/resources.csv`; it measures this local Windows environment,
not a clinical target device. Metadata records installed library versions.

Intervals use 1,000 paired duplicate-group draws and condition on fitted
models. They omit selection/training uncertainty, lack multiplicity correction,
and cannot resolve whether nonduplicate records represent independent patients.
All applicable rates had 1,000 valid draws; binary high-to-mid is undefined.
There is no cross-country transfer experiment or external validation. Retain
source-unit, label-construction, and feature-availability limitations from the
audit. These models predict the datasets' labels; they do not establish a
clinically safe minimum measurement set.

## Technical handoff status

The local dashboard is complete: supported input schemas, saved-pipeline
prediction parity, research views, and desktop/narrow-screen rendering have
been verified. See DASHBOARD_DEMO.md for the walkthrough and screenshots.
The technical reproduction check passed within the scope in REPRODUCE.md.
Report and slide authors can use the frozen numbers and three `final_*.png`
figures. Reports and slides await templates; submission-package preparation
and checks remain deferred.
