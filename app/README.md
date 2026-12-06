# Custom maternal-risk dashboard

The presentation dashboard uses a custom HTML/CSS/JavaScript frontend and a
FastAPI backend. Streamlit is not required to install or run this interface.
All fonts, charts, and assets work locally without CDNs or a Node build step.

From the repository root:

```powershell
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python scripts/run_dashboard.py
```

Open http://127.0.0.1:8000. Use `--port 8001` if needed. Stop with Ctrl+C.

## Presentation workflow

1. **Overview:** choose a dataset and introduce the full/reduced trade-off.
2. **Prediction lab:** run an invented example, switch measurement scenarios,
   and mark unavailable fields. Editing an input clears the previous result.
3. **Research evidence:** inspect performance intervals, confusion matrices,
   calibration, size/latency, development tiers, missingness, and ablations.
   Download the current aggregate table as CSV.
4. **Model insights:** switch between grouped SHAP and permutation importance;
   inspect fold variability and background stability.
5. **Project walkthrough:** use the study-design and interpretation notes.

The **Present** button hides workspace navigation for a wider projection view.
Press Escape or Exit presentation to restore it. It changes layout, not the
browser's full-screen setting. Desktop sidebar navigation becomes horizontally
scrollable navigation on narrow screens; tables scroll within their cards.

## Code and data

- `app/web/index.html`: accessible shell and navigation.
- `app/web/styles.css`: responsive design and presentation layout.
- `app/web/app.js`: view rendering, API calls, SVG charts, and input state.
- `src/maternal_risk/web_api.py`: typed API using the existing inference and
  provenance-verified aggregate modules.
- `scripts/run_dashboard.py`: loopback-only launch command.
- `tests/test_web_api.py`: API schema, evidence, missing-model, and validation
  checks. Existing inference tests protect scientific parity.

Inference needs the matching trusted `models/final_v1/` files. Aggregate views
work without model files. No training or input persistence occurs. Undefined
aggregate values become JSON null; dataset labels and source units stay
separate. Synthetic HbA1c defaults use the dataset's source scale (40), not a
clinical-unit conversion. Frozen scientific files and results are unchanged.

## Verification

Local Edge testing covered actual inference for all four recipes, input-change
result invalidation, reset, every evidence view, explanation methods, CSV
export, navigation, and presentation layout. All five views were checked at
390px and 768px widths with no horizontal page overflow or JavaScript errors.
Selected screenshots are in `results/figures/dashboard-custom/`.

The previous Streamlit interface remains in `app/dashboard.py` for reference.
It is not the default entry point; development requirements retain Streamlit
only so its existing regression tests can still run. The original reproduction
snapshot describes the earlier experiment environment and is not rewritten.

## Optional Bangladesh glucose extension

Prediction lab includes **Basic + glucose**: age, temperature, pulse, both
blood pressures, BMI, and glucose; no HbA1c. Build its local model once with
`python scripts/train_dashboard_glucose.py`. It uses the existing fixed
Random Forest settings and verified development records only. It does not
modify or evaluate the frozen final recipes/test results. The existing
glucose-addition cross-validation experiment motivates this extension;
those scores are not held-out scores for this saved pipeline.

The glucose input remains on the unresolved source scale. No glucometer
unit conversion is provided. Tanzania glucose remains in Full measurements.
The extension checks model and implementation fingerprints before inference.
Its model stays under ignored `models/`; aggregate metadata is tracked in
`results/dashboard_glucose/`. Retraining refuses to overwrite existing files.

### Tanzania Basic + glucose

Tanzania also offers Basic + glucose: age, first-visit temperature, pulse,
and glucose, excluding blood pressure. Run
`python scripts/train_dashboard_glucose.py --dataset tanzania` once to build
its separate Random Forest with the fixed baseline settings on development
records only. This four-input combination has no held-out evaluation or
claimed performance improvement. Tanzania glucose was 94.4% missing after
preparation. The source units remain unresolved. The frozen full model
still includes blood pressure and glucose. Bangladesh artifacts are unchanged.
