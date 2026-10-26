# Project decisions

## 2026-10-26: implementation ownership

The project owner will perform all technical work alone. Report and slide authoring are assigned separately to other group members. The technical owner supplies reproducible evidence and reviews technical accuracy. The research scope remains as described in the proposal; optional experiments may be deferred to protect the core milestones.

## 2026-10-26: repository hygiene

Use the existing repository on `main`. Keep raw/processed data, partition manifests, row-level predictions, model binaries, temporary previews, environments, and submission bundles out of Git by default. Track code, configuration, aggregate evidence, and documentation. Revisit artifact sharing deliberately at release time.

## 2026-10-26: Phase 1 acquisition and reusable EDA

Pin both proposal-cited version 1 datasets. Retain raw bytes and verify checksums. Preserve Tanzania's binary labels and Bangladesh's three labels pending the Phase 2 task protocol; do not pool datasets. Reproduce Bangladesh's paper filter in memory for audit without deleting raw records. Unresolved units and label timing must remain explicit.

All numerical EDA lives in an executed Jupyter notebook backed by reusable Python modules. CLI scripts acquire and audit data; a future dashboard should import the same functions. Aggregate outputs may be tracked; names and row-level data remain local.
