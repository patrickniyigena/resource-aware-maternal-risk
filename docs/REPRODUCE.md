# Technical reproduction guide

This is the technical portion of Phase 10. Report and slide authoring await
templates. Submission packaging and package checks are deferred. Phase 7's
remaining dashboard work is tracked separately in `app/README.md`.

## Isolated setup

Run from the repository root on Windows with Python 3.14.7:

```powershell
python -m venv tmp/reproduction-env
.\tmp\reproduction-env\Scripts\python -m pip install -r requirements-dev.txt
.\tmp\reproduction-env\Scripts\python -m pip install --no-deps -e .
.\tmp\reproduction-env\Scripts\python -m pip check
```

Do not add `--system-site-packages`. The original `.venv` inherited global
packages, including unrelated dependency conflicts. The dedicated verification
environment does not. For a later identical Windows/Python setup, install
`requirements-reproduction-win-py314.txt` instead of `requirements-dev.txt`,
then install this repository editable with `--no-deps`. The snapshot is specific
to the tested platform; use the normal requirements for other platforms.

## Code, inference, and dashboard checks

```powershell
.\tmp\reproduction-env\Scripts\python -m ruff check .
.\tmp\reproduction-env\Scripts\python -m ruff format --check .
.\tmp\reproduction-env\Scripts\python -m mypy
.\tmp\reproduction-env\Scripts\python -m unittest discover -s tests -v
.\tmp\reproduction-env\Scripts\python -m streamlit run app/dashboard.py
```

Open http://127.0.0.1:8501 and stop the server with Ctrl+C. Automated AppTest
checks cover view navigation, four measurement schemas, reset and missing-model
behavior. They do not replace browser visual/responsive review. The local-model
parity test checks all four saved pipelines with invented inputs; it skips in
CI when local models are absent. Synthetic inference tests still run in CI.

## Reproduce data and representative model results

```powershell
.\tmp\reproduction-env\Scripts\python scripts/download_data.py
.\tmp\reproduction-env\Scripts\python scripts/check_reproduction.py
```

The downloader verifies pinned existing files or downloads the exact versions
from `data/manifest.json`; it rejects checksum differences. Public source URLs,
licenses, and attribution are in `data/README.md`. Network access is needed for
a first download. Raw files and model binaries are intentionally not in Git.

The reproduction script requires the existing local final artifacts. It copies
verified raw sources into a temporary directory, regenerates audit profiles,
prepared features, exclusions, and grouped splits, and compares them with frozen
evidence. It then refits development fold 0 logistic regression separately for
each dataset and compares four metrics (absolute tolerance 1e-8) and exact
confusion matrices. It verifies the recorded final artifact hashes without
fitting final models or creating test predictions. Temporary data are removed.
Only aggregate verification evidence is written to `results/reproduction/`.

A data-only checkout can run the downloader and the earlier preparation steps,
but cannot verify omitted final models until those artifacts are reproduced or
provided locally from the trusted original run. Do not fabricate or bypass
model checksums to make inference work.

## Scope and full-run boundaries

This check is a same-owner, isolated-environment reproduction of preparation and
two representative development fits. It is not independent validation or a
complete rerun of the 50 baseline, 1,030 resource, and 40 calibration candidate
fits, explanations, and final evaluation. The measured verification runtime is
in `results/reproduction/verification.json`; installation/download time is extra
and depends on network and filesystem speed. Full-study runtime has not been
remeasured in the clean environment.

Full-study commands are listed in README phase sections and the corresponding
METHODS documents. Run a new full study only in a separate versioned working
copy with its own generated artifacts and prospective final plan. Timing fields,
serialized models, and metadata can differ across machines; overwriting the
original results can invalidate their downstream provenance. Existing final
runs are verify-only, and incomplete final runs require a documented recovery
decision. Do not delete their start marker to force another test evaluation.

No archive, submission manifest, report/slide export, package inspection, or
submission upload is produced by this workflow.


## Verified outcome (27 October 2026)

- Isolated Python 3.14.7 with no user/system site packages; `pip check` passes.
- All 53 tests pass, including local four-model inference parity. Ruff lint,
  formatting, and mypy pass in the isolated environment.
- Audit summary and both profile tables match; all six prepared CSV hashes
  and the grouped protocol summary match.
- Both dataset-specific logistic-regression development fold 0 fits match
  macro F1, high-risk recall, severe under-triage, and log loss at absolute
  tolerance 1e-8; confusion matrices match exactly.
- Frozen final input/output hashes pass. No new held-out predictions generated.
- Dashboard health and root page return HTTP 200 in the isolated environment;
  the smoke-test server was stopped afterward.
- Reproduction script runtime: 21.486 seconds on the recorded local machine,
  excluding dependency installation and the separate quality/UI checks.

Numerical dependencies SciPy 1.17.1, joblib 1.5.3, and threadpoolctl 3.6.0 are
now pinned explicitly to the original experiment environment. The full tested
dependency snapshot includes transitive dependencies for this Windows/Python
combination. Data downloads were not repeated: existing raw source files were
checksum-verified and copied into scratch space. No independent reviewer or
teammate ran this check. See `results/reproduction/verification.json` for
machine-readable evidence; final models and raw records remain local.
