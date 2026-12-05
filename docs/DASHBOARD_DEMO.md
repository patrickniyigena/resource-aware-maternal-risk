> Updated 4 December 2026: use the custom dashboard and presentation workflow
> in [app/README.md](../app/README.md). The Streamlit commands below document
> the previous interface and its historical verification.

# Dashboard demonstration and verification

## Launch

From the repository root, install `requirements-dashboard.txt`, then run:

```powershell
.venv\Scripts\python -m streamlit run app/dashboard.py
```

Open http://127.0.0.1:8501. Matching local models in `models/final_v1/` are
required for inference. All research views use tracked aggregates and work
without model binaries or raw datasets. Stop the local server with Ctrl+C.

## Five-minute walkthrough

1. **Inference (one minute):** select Tanzania / reduced and use the invented
   default values. Predict and read all probabilities. Mark pulse missing and
   predict again; explain that the saved training imputer supplies missing
   values. Reset restores the example. Enter age zero to show validation, then
   reset. Switch to Bangladesh / full to show its different inputs and labels.
2. **Held-out results (one minute):** select Results, a metric, and full/reduced
   or delta. Read the paired interval and supports. Delta means reduced minus
   full. Bangladesh changes estimator and features together. Compare confusion
   counts with the headline recall rather than presenting recall alone.
3. **Calibration and resources (one minute):** inspect high-risk reliability
   with bin supports, then serialized bytes and local inference latency.
   Empty calibration bins do not supply an observed rate.
4. **Development experiments (one minute):** inspect tiers, ablations, and
   missingness, choosing a model and mask mode. Fold SD is not a confidence
   interval; these are development experiments, not held-out performance.
5. **Interpretation and guide (one minute):** compare grouped SHAP magnitudes
   with permutation macro-F1 drops, then expand background stability. These
   summaries explain the models across development samples, not the current
   input. Finish with How to use and the final findings.

Use invented examples for demonstrations and screenshots. No input values are
written to disk by the dashboard. Source-unit uncertainty is shown on fields.

## Automated browser check

Optional browser tooling is separate from runtime requirements:

```powershell
.venv\Scripts\python -m pip install -r requirements-browser.txt
.venv\Scripts\python -m streamlit run app/dashboard.py --server.port=8507
# In another terminal:
.venv\Scripts\python scripts/check_dashboard_browser.py
```

The default uses installed Microsoft Edge in a separate headless profile.
The script records browser version and captures desktop and narrow-screen
screenshots under `results/figures/dashboard/`. It does not use a personal
browser session. See [Playwright browser documentation](https://playwright.dev/python/docs/browsers).
Stop the server after the check. Screenshots show synthetic inputs and shared
aggregate evidence only. Browser verification complements unit tests; it is
not a clinical validation or a claim of support for every browser/device.

## Fidelity and failure handling

`dashboard_data.py` checks the selected aggregate bytes and their upstream
tracked provenance before display. It never opens private models or prediction
records. Fingerprints assume the checkout metadata is trusted; they are not
signatures. Changed/missing evidence produces an error instead of a chart.
Inference verifies its recipe and model fingerprint before loading. Missing
models leave research views usable. No live model fitting or held-out tuning
occurs. The removed introductory banner remains removed.
