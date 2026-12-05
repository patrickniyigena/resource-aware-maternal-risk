# Resource-Aware Maternal Health Risk Stratification

**AI4E course project, Group 3**

**Study title:** Resource-Aware and Explainable Machine Learning for Maternal Health Risk Stratification

**Team:** Prince Ruganji, Patrick Niyigena, Ethel Kwagalakwe, Dagemawi Negash, and Yannick Ishimwe.

We study how maternal-risk prediction changes when fewer measurements are available. The project compares Logistic Regression, Decision Tree, Random Forest, and XGBoost, with a majority-class reference, on separate Tanzania and Bangladesh tasks. Evaluation includes macro F1, high-risk recall, severe under-triage, calibration, explanations, and computational resources.

Tanzania uses binary low/high labels; Bangladesh uses low/mid/high labels. Keep these tasks separate. For interpretation and study limitations, read the [final findings](docs/FINAL_FINDINGS.md) and [model card](docs/MODEL_CARD.md).

## Start here

| If you want to… | Start with |
| --- | --- |
| Understand the proposal and current scope | [Original proposal](<AI4E_Proposal_group3 .pdf>) and [project roadmap](docs/PROJECT_PLAN.md) |
| See the final results | [Final findings](docs/FINAL_FINDINGS.md), [results tables](docs/FINAL_RESULTS.md), and [figures](results/figures/) |
| Run or change the dashboard | [Quick start below](#quick-start), [dashboard instructions](app/README.md), and [dashboard plan](docs/DASHBOARD_PLAN.md) |
| Understand datasets, units, and labels | [Data audit](docs/DATA_AUDIT.md), [compatibility assessment](docs/DATA_COMPATIBILITY.md), and [data provenance](data/README.md) |
| Reproduce or validate the work | [Reproduction guide](docs/REPRODUCE.md) and [coding standards](docs/CODING_STANDARDS.md) |
| Prepare future report/slide content | [Shared evidence index](docs/TECHNICAL_HANDOFF.md) |
| Pick up remaining work | [Current status](#current-status) and [collaboration workflow](#collaboration-workflow) |

## Current status

Updated 27 October 2026.

| Phase | Status | What exists / what remains |
| --- | --- | --- |
| 1–2: data audit and protocol | Complete | Pinned sources, EDA, preparation rules, grouped splits |
| 3–4: baseline and resource experiments | Complete | Development comparisons, ablations, and missingness simulations |
| 5: calibration and explanations | Complete | Nested calibration, grouped explanations, frozen model selection |
| 6: held-out evaluation | Complete | Four frozen recipes, final metrics, paired intervals, model card |
| 7: dashboard | Complete | Inference, research views, provenance checks, 58 passing tests, desktop/mobile review, screenshots, and [demo guide](docs/DASHBOARD_DEMO.md) |
| 8–9: report and slides | Deferred | Waiting for course templates; writing and design remain in our shared project scope |
| 10: technical reproduction | Verified within stated scope | Isolated environment, exact preparation checks, representative development fits, inference parity, tests, and dashboard startup |
| Submission packaging and checks | Deferred | No submission archive, manifest review, final document inspection, or upload yet |

The technical reproduction check passed all 53 tests locally. It is a same-owner check of preparation and representative model fits, not a full experiment rerun or independent teammate reproduction. See [verification evidence](results/reproduction/verification.json).

## Quick start

### 1. Clone and create an isolated environment

The repository is private; your GitHub account must have access. The commands below use Windows PowerShell and the tested Python **3.14.7** environment. Run subsequent commands from the repository root.

```powershell
git clone https://github.com/patrickniyigena/resource-aware-maternal-risk.git
cd resource-aware-maternal-risk
python --version
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pip install --no-deps -e .
.venv\Scripts\python -m pip check
```

Create the environment without `--system-site-packages`. If `.venv` already exists, check its configuration or create a separate environment rather than reusing one that inherits global packages. The explicit interpreter paths above avoid PowerShell activation-policy issues. In VS Code, select `.venv` as the Python interpreter and notebook kernel.

On Linux/macOS, the corresponding interpreter is `.venv/bin/python`. CI runs on Linux with Python 3.14; the recorded local reproduction used Windows. For the exact tested Windows dependency snapshot, see [requirements-reproduction-win-py314.txt](requirements-reproduction-win-py314.txt) and the [reproduction guide](docs/REPRODUCE.md).

### 2. Run the custom dashboard

```powershell
.venv\Scripts\python scripts/run_dashboard.py
```

Open **http://127.0.0.1:8000**. Stop the server with `Ctrl+C`.

- **Prediction lab:** choose a dataset and full/reduced measurement scenario, enter values or mark fields missing, then inspect predicted labels and probabilities.
- **Research evidence:** explore saved final metrics, uncertainty intervals, and confusion matrices.
- **Project walkthrough:** read the walkthrough and interpretation of the results.

The server binds to the local machine. It does not train models or save entered measurements to disk. Example inputs are invented; measurement units and unresolved source units are displayed with the fields.

### 3. Know what a fresh clone contains

| Available immediately after setup | Requires local artifacts |
| --- | --- |
| Source code, documentation, configurations, saved notebook outputs, aggregate results and figures | Raw data, prepared rows, split manifests, trained models, and per-record predictions |
| Dashboard Results and How to use views | Dashboard inference needs the matching frozen models |
| Synthetic unit tests and dashboard interaction tests | Actual four-model parity test needs local models; it skips when absent |

For inference, obtain the trusted matching files from the project owner or follow the documented reproduction workflow. Place the four pipelines under `models/final_v1/`:

```text
bangladesh_full.joblib
bangladesh_reduced.joblib
tanzania_full.joblib
tanzania_reduced.joblib
```

The original run also has adjacent JSON recipe files. The loader checks model bytes against the tracked `results/final/metadata.json` and checks the recipe fingerprint before prediction. A model from a different run cannot simply replace these files. A missing-model message on a fresh clone is expected; Results remains available.

Some notebook cells and verification commands also require local artifacts even though their saved outputs can be viewed directly on GitHub. Read the relevant methods document before executing them.

## Repository map

Paths marked **local only** are Git-ignored and may not exist after cloning.

```text
resource-aware-maternal-risk/
├── README.md                    # Onboarding, navigation, and workflow
├── app/                         # Dashboard UI and launch instructions
├── src/maternal_risk/            # Reusable research and inference code
├── scripts/                     # Command-line entry points
├── notebooks/                   # Executed analysis narratives, phases 1–6
├── configs/                     # Versioned experiment and model recipes
├── data/
│   ├── README.md                # Sources, licenses, acquisition instructions
│   ├── manifest.json            # Pinned URLs, versions, sizes, checksums
│   ├── raw/                     # Immutable downloaded sources — local only
│   ├── processed/               # Prepared features/exclusions — local only
│   └── splits/                  # Row-level grouped partitions — local only
├── results/                     # Shared aggregate evidence and figures
│   └── predictions/             # Per-record predictions — local only
├── models/                      # Fitted pipelines and schemas — local only
├── docs/                        # Methods, findings, decisions, and plans
├── tests/                       # Synthetic correctness and UI checks
├── requirements-*.txt           # Dependency sets and tested snapshot
├── pyproject.toml               # Package, Ruff, and mypy configuration
├── .streamlit/config.toml       # Local server and telemetry settings
├── .github/workflows/quality.yml # Automated checks on pushes and PRs
├── .gitignore                   # Files excluded from Git
├── .gitattributes               # Text/binary and checksum-sensitive newlines
└── AGENTS.md                    # Repository instructions for coding agents
```

`reports/` and `slides/` are planned authoring locations, not completed deliverables. `submission/` is reserved and ignored; package work is deferred. `tmp/` holds ignored temporary verification environments and scratch files.

### Application and reusable Python modules

Reusable modules below live in [src/maternal_risk/](src/maternal_risk/). The dashboard and browser script have explicit paths. Put reusable calculations here; keep scripts and UI code focused on orchestration and presentation.

| File(s) | Responsibility |
| --- | --- |
| [app/web/](app/web/) | Custom responsive frontend: overview, inference, evidence, insights, and presentation layout |
| [web_api.py](src/maternal_risk/web_api.py) | Local API: strict inputs, frozen inference, and verified evidence |
| [scripts/run_dashboard.py](scripts/run_dashboard.py) | Launch the custom dashboard on localhost:8000 |
| [app/dashboard.py](app/dashboard.py) | Archived Streamlit interface, retained for comparison |
| [dashboard_data.py](src/maternal_risk/dashboard_data.py) | Verified aggregate loading, dataset filtering, and explanation fold summaries |
| [scripts/check_dashboard_browser.py](scripts/check_dashboard_browser.py) | Optional real-browser workflow check and screenshot capture |
| [inference.py](src/maternal_risk/inference.py) | Recipe lookup, measurement validation, model checksum verification, class probabilities |
| [acquisition.py](src/maternal_risk/acquisition.py) | Download pinned source files and verify checksums |
| [data.py](src/maternal_risk/data.py) | Repository root, dataset specifications, source loading |
| [audit.py](src/maternal_risk/audit.py) | Dataset summaries, column profiles, missingness analysis |
| [preparation.py](src/maternal_risk/preparation.py) | Eligibility, feature parsing, invalid-value handling, prepared metadata |
| [splitting.py](src/maternal_risk/splitting.py) | Reproducible grouped test/development partitions and folds |
| [protocol.py](src/maternal_risk/protocol.py) | Materialize and verify frozen prepared data and split artifacts |
| [modeling.py](src/maternal_risk/modeling.py) | Verified development-only loading and preprocessing/model factories |
| [evaluation.py](src/maternal_risk/evaluation.py) | Class metrics, error denominators, log loss, confusion matrices |
| [training.py](src/maternal_risk/training.py) | Full-feature baseline cross-validation |
| [resources.py](src/maternal_risk/resources.py) | Feature availability, measurement groups, reproducible missingness scenarios |
| [resource_training.py](src/maternal_risk/resource_training.py), [resource_validation.py](src/maternal_risk/resource_validation.py), [resource_reporting.py](src/maternal_risk/resource_reporting.py) | Run, verify, and summarize resource experiments |
| [calibration.py](src/maternal_risk/calibration.py) | Grouped calibration splits, probability diagnostics, selection rules |
| [explanations.py](src/maternal_risk/explanations.py) | Grouped Shapley and permutation calculations |
| [review_training.py](src/maternal_risk/review_training.py), [review_explanations.py](src/maternal_risk/review_explanations.py) | Development calibration and explanation experiments |
| [review_validation.py](src/maternal_risk/review_validation.py), [review_reporting.py](src/maternal_risk/review_reporting.py) | Verify review artifacts, freeze final recipes, produce evidence tables |
| [final_evaluation.py](src/maternal_risk/final_evaluation.py) | Frozen refits, held-out evaluation, paired group bootstrap, completed-run verification |
| [final_reporting.py](src/maternal_risk/final_reporting.py) | Final aggregate tables and figures |
| [provenance.py](src/maternal_risk/provenance.py) | Portable fingerprints for tracked text |
| [__init__.py](src/maternal_risk/__init__.py) | Python package initialization |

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

To download the pinned data and prepare the local partitions:

```powershell
.venv\Scripts\python scripts/download_data.py
.venv\Scripts\python scripts/prepare_data.py
```

These steps do not create trained models. For dependencies between later stages and the scope of safe reruns, use [REPRODUCE.md](docs/REPRODUCE.md) and each stage's methods document.

### Configurations, results, and documentation

| Location | What to expect |
| --- | --- |
| [configs/protocol_v1.json](configs/protocol_v1.json) | Task labels, feature tiers, preparation/split settings |
| [configs/baselines_v1.json](configs/baselines_v1.json) | Baseline estimator parameters and seeds |
| [configs/resources_v1.json](configs/resources_v1.json) | Resource availability and missingness experiment settings |
| [configs/review_v1.json](configs/review_v1.json) | Calibration, explanation, and development review settings |
| [configs/final_evaluation_v1.json](configs/final_evaluation_v1.json) | Four frozen recipes selected before final evaluation |
| [results/audit/](results/audit/), [results/protocol/](results/protocol/) | Cohort summaries, profiles, split counts, and provenance |
| [results/baselines/](results/baselines/), [results/resources/](results/resources/), [results/review/](results/review/) | Development-stage fold metrics, summaries, diagnostics, and metadata |
| [results/final/](results/final/) | Held-out metrics, paired intervals, aggregate bootstrap draws, reliability, resources, and hashes |
| [results/figures/](results/figures/) | Saved plots for discussion and future documents |
| [results/reproduction/](results/reproduction/) | Evidence from the isolated-environment technical check |
| [docs/](docs/) | `*_METHODS.md` explains the procedure; `*_RESULTS.md` contains generated tables; `*_FINDINGS.md` interprets evidence |
| [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md) | Study design, feature availability, split and evaluation rules |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Dated scope and methodological decisions |
| [docs/TECHNICAL_HANDOFF.md](docs/TECHNICAL_HANDOFF.md) | Shared evidence index for future writing; earlier phase sections retain historical context |
| [docs/SUBMISSION_CHECKLIST.md](docs/SUBMISSION_CHECKLIST.md) | Deliverable status, including deferred document/package work |

The `test_evaluated: false` field in the frozen final plan records its **pre-evaluation** state. Completion is recorded in `results/final/metadata.json`. Do not edit the historical plan just to change that flag.

### Dependency files and checks

| File | Purpose |
| --- | --- |
| [requirements-eda.txt](requirements-eda.txt) | Data analysis, plotting, notebooks, and acquisition |
| [requirements-modeling.txt](requirements-modeling.txt) | EDA dependencies plus pinned model/numerical libraries |
| [requirements-browser.txt](requirements-browser.txt) | Optional Playwright browser verification dependencies; requires a supported installed browser |
| [requirements-dashboard.txt](requirements-dashboard.txt) | Custom dashboard dependencies (FastAPI and Uvicorn) |
| [requirements-dev.txt](requirements-dev.txt) | Dashboard dependencies plus linting, typing, and development tools; use for collaboration |
| [requirements-reproduction-win-py314.txt](requirements-reproduction-win-py314.txt) | Full tested Windows/Python 3.14.7 dependency snapshot |
| [pyproject.toml](pyproject.toml) | Editable package installation and coding-tool settings |
| [.github/workflows/quality.yml](.github/workflows/quality.yml) | Linux CI: lint, format, types, and tests without raw datasets |

Tests in [tests/](tests/) mirror the areas they protect: audit, preparation, modeling, resources, calibration, explanations, review validation, final evaluation, inference, and dashboard interactions. Most use synthetic data. The actual frozen-model inference test runs only when the local model files exist.

## Collaboration workflow

1. Pull the latest `main` and agree on the task with the team. Keep the [roadmap](docs/PROJECT_PLAN.md) and [decision log](docs/DECISIONS.md) aligned with any scope changes.
2. Create a branch for the work, such as `feature/dashboard-calibration` or `docs/usage-guide`.
3. Make reusable logic changes in `src/maternal_risk/`, UI changes in `app/`, and prose changes in `docs/`. Notebooks should call the package rather than duplicate the implementation.
4. Run the checks below. For changed analysis, execute the affected notebook with the project interpreter and compare its aggregate outputs. Review plot changes visually.
5. Inspect `git diff` and stage only the intended files. Commit with a descriptive message, push the branch, and open a pull request describing the change and validation.
6. Ask a teammate to review before merging. Record actual contributions for the course disclosure requirements.

```powershell
git switch main
git pull --ff-only
git switch -c feature/your-change

.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
.venv\Scripts\python -m mypy
.venv\Scripts\python -m unittest discover -s tests -v
```

Follow [CODING_STANDARDS.md](docs/CODING_STANDARDS.md): PEP 8, Google-style docstrings, typed functions, 79-character Python lines, and meaningful tests for scientific assumptions. CI checks code automatically; it does not download raw datasets, rebuild the full study, or visually review the dashboard.

### Preserve the existing evidence

- Raw sources, split assignments, final recipes, and provenance-checked code/artifacts underpin the recorded results. Discuss changes to them before running experiments; use a separate versioned working copy for a new study run.
- Treat generated tables and figures as outputs. Change their producing code and regenerate them through the documented workflow rather than editing numbers manually.
- A completed final-evaluation run verifies saved outputs on repeat execution. Do not remove its start marker, rewrite hashes, or retune on the held-out results to make a rerun pass.
- Keep `.gitattributes` intact: final result files preserve exact bytes for checksum verification.
- Keep `.gitignore` exclusions intact. Do not commit raw/prepared records, per-record predictions, model binaries, environments, credentials, or temporary files. Shared results are aggregate evidence.

### Common setup issues

| Symptom | What to check |
| --- | --- |
| `No module named maternal_risk` | Install editable with the same interpreter: `.venv\Scripts\python -m pip install --no-deps -e .` |
| `No module named streamlit` | Install `requirements-dev.txt` or `requirements-dashboard.txt` in that environment |
| Dashboard says the local model is unavailable | Obtain the matching local artifacts; the Git clone does not contain `models/` |
| Notebook cannot find data or predictions | Its saved output is viewable, but execution needs the phase-specific local artifacts |
| Checksum or frozen-artifact mismatch | Check versions and accidental edits against Git; do not bypass the verification or overwrite the frozen plan |
| Dependency conflicts from unrelated software | Create a new isolated environment; do not enable system-site packages |

## Remaining work to coordinate

Phase 7 is complete, including research views, aggregate provenance checks, browser visual review, and a documented demo. Report and slide work will resume when templates are available. Submission-package preparation and checks remain deferred. See [DASHBOARD_PLAN.md](docs/DASHBOARD_PLAN.md) and [PROJECT_PLAN.md](docs/PROJECT_PLAN.md) before choosing a task.
