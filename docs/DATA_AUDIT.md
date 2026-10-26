# Phase 1 data audit

Audit date: 26 October 2026. Source files are unchanged and checksum-verified. Reproduce every aggregate using `python scripts/audit_data.py` and the executed notebook `notebooks/01_data_audit_eda.ipynb`. Complete profiles are in `results/audit/column_profiles.csv`; class-specific missingness is in `results/audit/missingness_by_class.csv`.

## Main findings

| Check | Tanzania v1 | Bangladesh v1 |
| --- | --- | --- |
| Raw shape | 8,817 rows x 683 columns | 6,103 rows x 11 columns |
| Target | `Risk`: high 5,510; low 3,307 | `Status`: high risk 2,059; mid risk 2,043; low risk 2,001 |
| Explicit blank cells under pandas CSV parsing | 3,694,927 | 0 |
| Entirely blank columns | 7 | 0 |
| Unique source row IDs | 8,817 SN values | 6,103 Patient ID values |
| Exact duplicate rows including identifiers | 0 | 0 |
| Duplicate excess rows after excluding identifiers | 1 | 1 |
| Conflicting labels among identical full predictor vectors | 0 | 0 |

A duplicate excess count of one means one extra copy beyond the first occurrence. Unique IDs do not establish unique people. Bangladesh names repeat and must not be used to infer participant linkage. No names, identifiers, or patient-level examples are exported to the tracked results.

## Tanzania: longitudinal fields and incomplete measurements

The file is wide: one source row includes baseline fields, antenatal visits v1-v8, delivery variables, and post-delivery visits. The supplied metadata PDF identifies the visit suffixes. Using every column for first-visit screening would leak future information. A Phase 2 feature allowlist must exclude delivery/post-delivery outcomes, later visits, and inappropriate action/derived variables.

`Risk` is binary. The supplied metadata does not establish its exact construction or assignment time. Preserve these labels and document their limitations; do not invent a middle-risk class. Site/region fields are not exposed in the CSV even though the source description covers multiple regions. Reproductive dates exist but do not by themselves establish a reliable observation timestamp for temporal validation.

| First-visit field | Raw blanks | Numeric entries | Interpretation |
| --- | ---: | ---: | --- |
| Body temperature | 55 | 6,174 | Missing-token normalization finds 2,643 unavailable entries |
| Pulse | 55 | 7,669 | Missing-token normalization finds 1,143 unavailable entries; five other nonnumeric entries |
| Blood sugar result | 7,963 | 493 | Another 361 entries are categorical `negative`; do not interpret as a concentration |
| Blood pressure | 55 | Not a scalar | 8,657 rows match a numeric systolic/diastolic pair parser |

Blood-sugar blank rate is 90.31%, while numeric concentration availability is only 5.59%. These are different measures. `negative` is not a missing token or a valid numerical concentration. Later-visit availability uses all 8,817 source rows as the denominator; it includes absent visits and must not be interpreted as test availability among visit attendees.

Additional flags: one age exceeds 60 (maximum 121); three heights are zero; five numeric baseline weights exceed 300 (maximum 11,080); 411 baseline weights contain the string `no`. First-visit hemoglobin reaches 137. These are review flags, not approved deletion/imputation rules. The audit does not silently correct them.

## Bangladesh: raw versus paper-filtered cohort

The proposal's 6,058 count refers to the paper-filtered cohort. The downloadable file contains 6,103 records. The paper describes removing records for age above 100, temperature outside 95-105 F, or diastolic pressure below 50. Applying those rules in memory flags 1, 43, and 1 records respectively, with a union of 45. The remaining 6,058 labels are high 2,016, mid 2,043, and low 1,999. All counts reproduce the published cohort. [Dataset paper](https://doi.org/10.1186/s12911-026-03343-1)

The eight measurement columns have no parsed missing values, but completeness does not imply valid measurements. `Patient ID` and `Name` must be excluded from predictors. The temperature header has trailing whitespace, which Phase 2 should normalize explicitly.

Fasting glucose is headed mg/dl but ranges from 3.5 to 8.9. HbA1c ranges from 30 to 50 with no unit in its header. Units remain unresolved; do not silently relabel or convert. There are no explicit facility, region, visit, or observation-time columns for facility-held-out or temporal evaluation.

The paper describes expert validation against automated risk classifications. The precise label-generation procedure and its dependence on the supplied measurements remain a limitation for claims about future clinical outcomes. [Dataset paper](https://doi.org/10.1186/s12911-026-03343-1)

## Reproducibility and checks

- Both data sources are pinned to the proposal's version 1; publisher checksums and local SHA-256 values match.
- Downloader refuses corrupted existing files rather than overwriting them.
- Raw inputs remain under Git-ignored `data/raw/`.
- Profiles enumerate every column without exporting individual records or free-text values.
- Missing tokens are explicit in the module. Zero, `no`, and `negative` are not globally recoded.
- Four focused unit tests cover missing tokens, filter boundaries/overlap, conflicting duplicate labels, and checksum corruption.
- Notebook assertions verify the Bangladesh cohort and class-count reconciliation.

## Phase 1 outcome and Phase 2 prerequisites

Acquisition and the initial reproducible EDA are complete. This is not yet a modeling-ready dataset release.

1. Define Tanzania as a binary task and Bangladesh as a separate three-class task; record this amendment to the proposal.
2. Resolve or explicitly constrain uncertain glucose/temperature units and label provenance. If documentation cannot establish them, retain the limitation and avoid clinically interpreted cross-dataset conversion or deployment claims.
3. Choose a Tanzania prediction time and explicit predictor allowlist.
4. Approve cleaning rules, missingness semantics, duplicate handling, and patient-independence assumptions before freezing partitions.
5. Keep cross-dataset pooling and transfer out of the core experiment until compatibility is established.

No preprocessing pipeline, train/test split, model training, or permanent record deletion has been performed.
