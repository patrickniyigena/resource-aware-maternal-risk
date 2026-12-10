# Resource-aware maternal risk classification

Compare maternal-risk classification as available measurements change, using
separate Tanzania (low/high) and Bangladesh (low/mid/high) datasets. The project
includes reproducible EDA, fixed model comparisons, measurement tiers,
missingness simulations, calibration, grouped explanations, and a local dashboard.

## Quick start

Use Python 3.14 and run commands from the repository root. The recorded
research environment used Python 3.14.7 on Windows; exact versions are in
`requirements-reproduction-win-py314.txt`.

```powershell
git clone https://github.com/patrickniyigena/resource-aware-maternal-risk.git
cd resource-aware-maternal-risk
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python scripts/run_dashboard.py
```

Open http://127.0.0.1:8000. On Linux/macOS use `.venv/bin/python`.
See [dashboard instructions](app/README.md) for the interface and glucose options.

A fresh clone includes aggregate research evidence, code, configurations,
and notebooks. Inference additionally needs the matching trusted model files
under `models/`; raw data, prepared records, split manifests, and per-record
predictions are local only. The dashboard does not train or save entered inputs.
Never load model binaries from untrusted sources.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/maternal_risk/` | Typed Python modules for acquisition, audit, preparation, modeling, evaluation, explanations, and inference |
| `scripts/` | Command-line entry points importing those modules |
| `notebooks/` | EDA and stage-by-stage analysis, with aggregate outputs |
| `app/web/` | Custom HTML/CSS/JavaScript interface |
| `src/maternal_risk/web_api.py` | Local FastAPI endpoints |
| `configs/` | Frozen experiment settings, tiers, and selected model recipes |
| `data/manifest.json` | Source versions and checksums; see [data notes](data/README.md) |
| `results/` | Aggregate metrics, provenance, and figures; per-record predictions are excluded |
| `tests/` | Scientific-assumption, provenance, and interface tests |
| `requirements-*.txt`, `pyproject.toml` | Dependencies, packaging, linting, and typing configuration |

Course proposals, reports, slides, and the entire `docs/` folder are intentionally
local only. They are not required to browse aggregate dashboard results.
The reader verifies public code/configuration and aggregate checksums; absent
private documents are excluded from that verification. If private methods
files are present locally, their checksums are still verified.

## Research results

| Dataset | Selected recipe | Held-out macro-F1 | High-risk recall |
| --- | --- | ---: | ---: |
| Tanzania | Full six inputs, sigmoid Logistic Regression | 0.5475 | 90.47% |
| Tanzania | Reduced three inputs, sigmoid Logistic Regression | 0.5367 | 93.38% |
| Bangladesh | Full eight inputs, Random Forest | 0.9902 | 97.28% |
| Bangladesh | Reduced six inputs, sigmoid XGBoost | 0.8956 | 81.93% |

Full results and uncertainty are in `results/final/`. Tanzania's higher reduced
recall accompanies more false alarms. Bangladesh's full/reduced comparison
changes both measurements and model family. Glucose dashboard extensions
were fitted on development records only and have no new held-out evaluation.

These experiments predict recorded dataset labels. Source units and label
construction have unresolved limitations; duplicate grouping does not prove
patient independence. There is no external or prospective clinical validation.

## Reproduction and collaboration

### Scripts and notebooks

Scripts run from the repository root using `.venv\Scripts\python scripts/<name>.py`. This table explains the workflow; it is **not** an instruction to rerun every experiment in the shared working copy.

| Stage | Script(s) in [scripts/](scripts/) | Notebook / output |
| --- | --- | --- |
| Acquire and audit | `download_data.py`, `audit_data.py` | [01_data_audit_eda.ipynb](notebooks/01_data_audit_eda.ipynb), `results/audit/` |
| Prepare and split | `prepare_data.py` | [02_preparation_and_splits.ipynb](notebooks/02_preparation_and_splits.ipynb), `results/protocol/` |
| Baselines | `train_baselines.py` | [03_baseline_models.ipynb](notebooks/03_baseline_models.ipynb), `results/baselines/` |
| Resource experiments | `run_resource_experiments.py`, `summarize_resources.py` | [04_resource_experiments.ipynb](notebooks/04_resource_experiments.ipynb), `results/resources/` |
| Calibration and explanations | `run_development_review.py`, `summarize_review.py` | [05_calibration_explanations.ipynb](notebooks/05_calibration_explanations.ipynb), `results/review/` |
| Final evaluation | `evaluate_final.py`, `summarize_final.py` | [06_final_evaluation.ipynb](notebooks/06_final_evaluation.ipynb), `results/final/` |
| Technical reproduction | `check_reproduction.py` | `results/reproduction/verification.json`; requires isolated environment and local artifacts |
| Execute a notebook | `run_eda.py --notebook notebooks/<filename>.ipynb` | Executes with the active Python interpreter and saves after success |


Full historical training/evaluation verification can require the original
private methods documents and local data/model artifacts; the public checkout
is not a standalone archive of the course submission. Do not bypass training
provenance checks or overwrite frozen results. Use an isolated checkout for new
experiments and new versioned paths for changed protocols.

Follow PEP 8, Google-style docstrings, type annotations, and 79-character Python
lines. Keep reusable logic in `src/maternal_risk/` and use scripts/notebooks as
entry points. Work on a branch and preserve the frozen cohort and partition rules.

```powershell
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy
.venv\Scripts\python -m unittest discover -s tests -v
```

Before committing, check `git diff --cached` for personal information, secrets,
and row-level data. Do not force-add ignored documents, environments, models,
or datasets. Only share aggregate analysis outputs.
