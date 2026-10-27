# Local dashboard — Phase 7 checkpoint

From the repository root:

```powershell
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m streamlit run app/dashboard.py
```

Open http://127.0.0.1:8501. The checked-in Streamlit configuration binds to
loopback and disables usage telemetry. Keep launch commands at the repository
root so that configuration is loaded. No deployment is required.

Implemented: synthetic inference for all four frozen recipes, explicit missing
fields, validation, model checksum verification before deserialization,
probabilities, reset, final aggregate tables/charts, confusion matrices, and
usage guidance. No inputs are written to disk. Source-scale examples are
invented, not clinical reference values. Unresolved units remain unresolved.
Invalid values are rejected; explicit missing fields use saved imputation.

Inference requires trusted local `models/final_v1/` artifacts reproduced by
Phases 1–6. Missing models do not block the Results view. Never replace the
frozen recipe to accommodate unsupported inputs. No training occurs in the UI.

Verification: synthetic unit tests and Streamlit AppTest cover inference,
view navigation, all four scenario schemas, reset, and missing-model behavior. A local-only test also checks
prediction parity with all four frozen pipelines using invented measurements;
it skips when model files are unavailable in CI. Local startup and the HTTP
health/page responses were also verified. The smoke-test server was stopped.
AppTest reference: https://docs.streamlit.io/develop/api-reference/app-testing

Remaining before Phase 7 completion: browser visual/responsive review;
calibration, development missingness/resource exploration and interpretation
views; aggregate provenance checks in the UI; broader invalid-input/error
interaction coverage; screenshots and final demo script. This is a working
checkpoint, not a claim that the full dashboard plan is complete.

Environment note: the existing local environment exposes user-installed
packages. Pip reported an unrelated Great Expectations/Altair version conflict;
Great Expectations is not used by this project. Clean-environment installation
remains part of the reproduction phase.
