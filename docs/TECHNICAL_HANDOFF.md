# Technical handoff to report and slide authors

## Ownership

The project owner handles all technical work. Report and slide authors are responsible for drafting and presentation design. Their names and course deadlines are still to be confirmed.

## Current evidence status

Phase 1 acquisition and initial EDA are complete. Use `DATA_AUDIT.md`, `DATA_COMPATIBILITY.md`, the executed EDA notebook, and `results/audit/` for verified dataset facts. No model results exist yet. Tanzania is binary; Bangladesh has 6,103 raw rows and 6,058 after reproducing paper filters. Do not present anticipated model performance as a finding.

## Handoff package for each milestone

- Methods notes: dataset version, task/labels, eligible population, feature tiers, splits, preprocessing, models, tuning, and seeds.
- Aggregate results: machine-readable tables, metric definitions, denominators, uncertainty, and run/commit identifiers.
- Figures: exported plots with captions, units, sample sizes, and a one-sentence interpretation.
- Limitations: label provenance, missingness assumptions, leakage checks, compatibility limits, and unsupported claims.
- Sources: dataset citations and verified references for claims used in the write-up.
- Prototype: synthetic demonstration cases, launch instructions, expected behavior, and supported inputs.

## Review and freeze

Label all development-stage evidence PRELIMINARY. In Week 14, supply a frozen evidence bundle and record its code revision and result identifiers here. Report/slide authors should use those files rather than transcribing numbers from screenshots. The technical owner reviews all numerical and methodological claims before final export.

## Pending

- Report author(s): unassigned.
- Slide author(s): unassigned.
- Course deadline and format: not yet provided.
- Frozen results revision: not yet available.

## Phase 2 evidence

Use `EXPERIMENT_PROTOCOL.md`, `configs/protocol_v1.json`, `results/protocol/v1_summary.json`, and notebook 02 for Methods. Tanzania: 7,053 development / 1,764 test records. Bangladesh: 4,846 / 1,212. Five development folds are frozen per dataset. These are cohort and design results, not prediction performance. Preserve the distinction between raw completeness and missing values introduced by parsing/consistency rules.

## Phase 3 evidence

Use `BASELINE_METHODS.md`, `BASELINE_RESULTS.md`, notebook 03, and `results/baselines/` for development results. The experiment includes 50 fold fits and 10 model/dataset configurations. Report mean and fold standard deviation explicitly, and distinguish pooled out-of-fold confusion matrices from fold means. Do not label these as test-set or clinical-validation results. No final model has been selected.
