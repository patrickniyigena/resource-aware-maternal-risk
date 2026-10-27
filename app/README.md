# Local dashboard — Phase 7 complete

From the repository root:

```powershell
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m streamlit run app/dashboard.py
```

Open http://127.0.0.1:8501. Launch from the repository root to load the
loopback-only configuration with usage telemetry disabled.

| View | What it provides |
| --- | --- |
| Inference | Four frozen dataset/full/reduced recipes, explicit missing fields, validation, probabilities, and reset |
| Results | Held-out performance and paired intervals, confusion matrices, reliability, resource measurements, development tiers, ablations, and missingness |
| Interpretation | Grouped SHAP and permutation importance with fold summaries and stability evidence |
| How to use | Synthetic walkthrough, source-unit handling, and study findings |

Inference requires trusted local `models/final_v1/` artifacts from Phases 1–6.
Aggregate exploration works without models. Model and aggregate fingerprints
are verified before use; missing or changed evidence produces an error.
No training occurs in the interface and no entered values are saved to disk.
Explicit missing values use saved preprocessing; invalid values are rejected.
Source-scale examples are invented and unknown units remain identified.
Interpretation describes development evidence, not the current input.

Verification completed on 27 October 2026: 58 tests passed, alongside Ruff
lint/format and mypy. Tests cover all four schemas, reset, invalid inputs,
missing models, dataset isolation, provenance rejection, research views, and
local prediction parity. The parity test skips when model files are absent.
Headless Edge exercised real inference and navigation at 1440×1800; the
390×1100 viewport had no horizontal page overflow. Screenshots were visually
reviewed. This does not claim coverage of every browser or device.

See the [five-minute demo and optional browser checks](../docs/DASHBOARD_DEMO.md)
and [screenshots and verification record](../results/figures/dashboard/).
Install `requirements-browser.txt` only when running the browser check.
Technical reproduction scope is documented in [REPRODUCE.md](../docs/REPRODUCE.md).
Reports, slides, and submission-package checks remain deferred.
