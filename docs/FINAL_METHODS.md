# Frozen final evaluation methods

Phase 6 uses the four recipes in `configs/final_evaluation_v1.json` without
further selection, tuning, threshold adjustment, or abstention. This methods
file and the runner are committed before inspecting held-out performance.

Each pipeline is refitted on all development records. Sigmoid calibration
uses three grouped inner folds and the frozen seeds, then fits the base model
on all development records (`ensemble=False`). All four fitted pipelines are
saved locally and checked for exact prediction parity after reload before
any held-out predictions are computed. Original test partitions stay fixed.

Report macro F1 over the complete class set (absent-class F1 is zero), high-risk
recall, severe under-triage (high to low / true high), high-to-mid for Bangladesh,
log loss, multiclass Brier (sum over classes), and high-versus-rest Brier.
Confusion matrices include support and row-normalized rates. Reliability uses
10 equal-width bins, with probability one in the last bin.

For each dataset, sample G duplicate groups with replacement from the G test
groups, retaining all records and multiplicities for each sampled group.
Use 1,000 draws and seed 20261026, with the SAME draw for full and reduced.
Report 2.5th and 97.5th percentiles (linear interpolation) for each metric and
paired reduced-minus-full differences. Draws are not class-stratified.
Undefined high-risk rates are excluded with valid replicate counts reported;
binary high-to-mid remains undefined. Sample row counts can vary with group
size. Confidence intervals are conditional on these fitted models and cohorts;
they exclude model-selection and training uncertainty. Duplicate groups are
not proven independent patients. These are descriptive intervals without
multiplicity correction. A difference interval is not a clinical safety test.

Model size is serialized bytes. Single-row prediction latency uses the first
development row, five warmups and 50 repeats, reporting median and p95 on the
recorded local platform. It is not a target-device benchmark.

Only aggregate metrics and bootstrap statistics enter Git. Individual held-out
probabilities and fitted models remain ignored locally. An exclusive started
marker prevents silent repetition after interrupted runs. Completed reruns
verify saved artifacts; they never fit or predict again. An interrupted run
requires inspection and a documented recovery decision. Methods and recipe
hashes are retained in completion metadata. The old plan's `test_evaluated`
field records its historical pre-test state; completion lives in results.

Full versus reduced Bangladesh comparisons change both estimator and feature
set; do not attribute their difference solely to lab removal. No external
validation or clinical deployment claim follows from this evaluation.
