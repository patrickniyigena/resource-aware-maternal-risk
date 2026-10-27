# Resource-Aware Maternal Health Risk Stratification


**Title:** Resource-Aware and Explainable Machine Learning for Maternal Health Risk Stratification

AI4E course project, Group 3. Team: Prince Ruganji, Patrick Niyigena, Ethel Kwagalakwe, Dagemawi Negash, and Yannick Ishimwe.

## Research question

How reliably and safely can maternal health risk be stratified when only limited clinical measurements are available in resource-constrained settings?

The proposed study uses Tanzania as the primary case study and Bangladesh for controlled measurement-ablation experiments. It compares Logistic Regression, Decision Tree, Random Forest, and XGBoost across measurement-availability scenarios. Evaluation emphasizes macro-F1, high-risk recall, severe under-triage, calibration, explainability, and computational efficiency.

The intended prototype is an educational demonstration of the research, not a clinically validated screening system.

## Project status

Phase 1 acquisition and initial EDA are complete. Both proposal-cited version 1 datasets are downloaded locally and checksum-verified. Tanzania contains 8,817 records with binary labels; Bangladesh contains 6,103 raw records, with the paper's filters reproducing 6,058 records. Phase 2 now defines separate tasks, explicit feature tiers, fixed parsing rules, and frozen grouped splits. Unit and label-provenance limits remain explicit; Phases 3 and 4 are complete: full-feature baselines, resource tiers, measurement ablations, and missingness experiments have been verified on development folds. Phase 5 nested calibration, grouped explanations, error analysis, and research selection are also complete. Phase 6 held-out evaluation is complete with paired duplicate-group uncertainty; see the final findings below.

- [Executed EDA notebook](notebooks/01_data_audit_eda.ipynb)
- [Audit findings](docs/DATA_AUDIT.md)
- [Compatibility and feature definitions](docs/DATA_COMPATIBILITY.md)
- [Data provenance and reproduction commands](data/README.md)

- [Original proposal](<AI4E_Proposal_group3 .pdf>)
- [Full project roadmap](docs/PROJECT_PLAN.md)
- [Final submission checklist](docs/SUBMISSION_CHECKLIST.md)

The roadmap follows the proposal's course Weeks 10-15. Calendar dates and final submission requirements must be filled in from the course rubric.

## Intended outputs

1. Audited datasets and reproducible preprocessing pipelines.
2. Full-feature baselines and controlled measurement-availability experiments.
3. Safety, calibration, robustness, and explanation analyses.
4. A lightweight local prototype using a frozen model pipeline.
5. A final report, presentation, and reproducibility package.

## Reproduce the data audit

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-eda.txt
python -m pip install -e .
python scripts/download_data.py
python scripts/audit_data.py
python -m unittest discover -s tests -v
python scripts/run_eda.py
```

Open `notebooks/01_data_audit_eda.ipynb` in VS Code for interactive EDA. The notebook imports reusable functions from `src/maternal_risk/`; future dashboards can use those same functions. Raw files remain local and are ignored by Git. See `data/README.md` for environment details.

## Ownership and next milestone

We will handle the complete project together: implementation, experiments, evaluation, dashboard, reproducibility, Git, report writing, and slide preparation. This supersedes the earlier plan to delegate report and slides to other members.

Next is **Phase 7: the local dashboard**, covering inference, results visualization, and usage guidance with synthetic examples. Then Phase 8 completes the report, Phase 9 the slides and demo, and Phase 10 reproduction and submission packaging. See the [dashboard plan](docs/DASHBOARD_PLAN.md), [remaining phases](docs/PROJECT_PLAN.md#12-remaining-phases-and-immediate-next-actions), and [shared evidence index](docs/TECHNICAL_HANDOFF.md).

## Code quality

Follow the [coding standards](docs/CODING_STANDARDS.md). Install `requirements-dev.txt` for Ruff, mypy, and test dependencies. Checks cover Python modules, scripts, tests, and notebook formatting.

## Phase 2: experiment design and preparation

- [Frozen experiment protocol](docs/EXPERIMENT_PROTOCOL.md)
- [Preparation and split notebook](notebooks/02_preparation_and_splits.ipynb)
- [Machine-readable configuration](configs/protocol_v1.json)
- [Aggregate split report](results/protocol/v1_summary.json)

```powershell
python -m pip install -r requirements-modeling.txt
python -m pip install -e .
python scripts/prepare_data.py
python scripts/run_eda.py --notebook notebooks/02_preparation_and_splits.ipynb
```

Run in the project environment. Prepared records and partition manifests remain local and Git-ignored. Phase 2 itself fits no models; Phase 3 now fits fold-specific preprocessing and baselines.

## Phase 3: development baselines

- [Baseline results](docs/BASELINE_RESULTS.md)
- [Methods and reproduction](docs/BASELINE_METHODS.md)
- [Executed comparison notebook](notebooks/03_baseline_models.ipynb)

```powershell
python -m pip install -r requirements-modeling.txt
python -m pip install -e .
python scripts/train_baselines.py
python scripts/run_eda.py --notebook notebooks/03_baseline_models.ipynb
```

The comparison covers five model families on five development folds per dataset. No held-out test predictions are produced. Aggregates are tracked; fitted pipelines and record-level predictions remain local.

## Phase 4: resource availability experiments

- [Results and interpretation](docs/RESOURCE_FINDINGS.md)
- [Generated evidence tables](docs/RESOURCE_RESULTS.md)
- [Methods](docs/RESOURCE_METHODS.md)
- [Executed resource notebook](notebooks/04_resource_experiments.ipynb)
- [Verification status](docs/PHASE4_STATUS.md)

```powershell
python scripts/run_resource_experiments.py
python scripts/summarize_resources.py
python scripts/run_eda.py --notebook notebooks/04_resource_experiments.ipynb
```

The completed run contains 206 comparisons and 1,030 fold fits. Aggregate results and three figures are tracked; record-level predictions remain local. The notebook verifies provenance, development coverage, shared masks, and agreement with Phase 3 references. Phase 4 made no final selection; Phase 5 now freezes research comparison recipes without claiming a clinically safe tier.

## Phase 5: calibration, explanations, and selection

- [Findings and selection trade-offs](docs/REVIEW_FINDINGS.md)
- [Generated evidence tables](docs/REVIEW_RESULTS.md)
- [Frozen methods](docs/REVIEW_METHODS.md)
- [Executed review notebook](notebooks/05_calibration_explanations.ipynb)
- [Recipes for later held-out evaluation](configs/final_evaluation_v1.json)

```powershell
python scripts/run_development_review.py
python scripts/summarize_review.py
python scripts/run_eda.py --notebook notebooks/05_calibration_explanations.ipynb
```

The review compares raw and nested sigmoid versions of four development-selected candidates, with 40 outer candidate fits and 100 base-estimator fits. It verifies inner group isolation, training-only explanation backgrounds, and local attribution additivity. Four figures and aggregate diagnostics are tracked. Models and individual records remain local. The final-plan writer rejects changes to an existing frozen plan; repeated experiments that change provenance require an explicit version decision.


## Phase 6: final held-out evaluation

- [Findings and limitations](docs/FINAL_FINDINGS.md)
- [Generated results and paired intervals](docs/FINAL_RESULTS.md)
- [Frozen methods](docs/FINAL_METHODS.md)
- [Executed final notebook](notebooks/06_final_evaluation.ipynb)
- [Model card](docs/MODEL_CARD.md)

```powershell
python scripts/evaluate_final.py
python scripts/summarize_final.py
python scripts/run_eda.py --notebook notebooks/06_final_evaluation.ipynb
```

Run after reproducing Phases 1-5. The evaluator refits four frozen recipes on
development data, then evaluates the fixed test partitions. Completed reruns
verify saved artifacts; an interrupted run requires inspection before recovery.
Aggregate evidence and figures are tracked; models and individual predictions
remain local. The notebook verifies local artifacts before reading aggregates.
No model is claimed clinically safe. Prototype and final packaging remain next.


## Phase 7 checkpoint: local dashboard

```powershell
.venv\Scripts\python -m pip install -r requirements-dashboard.txt
.venv\Scripts\python -m streamlit run app/dashboard.py
```

Open http://127.0.0.1:8501 from this machine. The first checkpoint supports
synthetic inference, final results exploration, and usage guidance. See
[dashboard instructions and remaining work](app/README.md). Phase 7 remains
in progress; visual review and the richer research views are still pending.
