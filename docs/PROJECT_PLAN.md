# Project roadmap: proposal to final submission

Prepared 26 October 2026 from the Group 3 proposal dated 23 October 2026.

## 1. Title, objective, and scope

**Repository slug:** `resource-aware-maternal-risk`

**Display title:** Resource-Aware Maternal Health Risk Stratification

**Report title:** Resource-Aware and Explainable Machine Learning for Maternal Health Risk Stratification

The repository name describes both the application and the distinguishing research contribution. Keep the proposal's full title for the report. The local directory is now named `resource-aware-maternal-risk`.

The objective is to quantify the trade-off between available clinical measurements and maternal-risk prediction, especially high-risk recall and High Risk -> Low Risk errors. A useful outcome can be a well-supported finding that a reduced measurement set performs poorly; project success does not depend on beating every baseline.

### Proposal commitments

- Tanzania is the primary East African case study; Bangladesh supports controlled feature-ablation experiments.
- Analyze datasets separately initially. Compare across datasets only if variables and risk definitions are compatible.
- Compare Logistic Regression, Decision Tree, Random Forest, and XGBoost.
- Evaluate macro-F1, high-risk recall, confusion matrices, severe under-triage, model size, and inference time.
- Include calibration, SHAP, robustness, error analysis, a lightweight prototype, a final report, and a presentation.
- Work through course Weeks 10ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“15.

### Planning recommendations

The split strategy, resource tiers, experiment sizes, file names, role allocation, and packaging below are proposed implementation choices. The proposal does not specify a grading rubric, exact calendar deadline, report length, slide limit, or required archive format. Confirm these at kickoff rather than treating this plan as the instructor's submission specification.

Keep cross-dataset transfer, extensive hyperparameter searches, and deployment beyond a local demonstration optional. Do not add deep learning or a production clinical workflow to the core scope.

## 2. Research questions and evidence

| Question | Experiment | Evidence to deliver |
| --- | --- | --- |
| How much performance is lost when measurements are unavailable? | Compare full and reduced feature sets on identical held-out records | Tier comparison table and performance-versus-availability plot |
| Which missing measurements most affect high-risk detection? | Remove one measurement group at a time | Changes in high-risk recall and severe under-triage, with uncertainty |
| How does occasional missingness differ from permanent unavailability? | Evaluate a separate missingness simulation | Missingness curves and assumptions |
| Which configurations balance prediction quality and efficiency? | Measure model size and end-to-end prediction latency | Trade-off table on stated hardware |
| Are explanations and error patterns stable? | SHAP, permutation importance, repeat runs, and error review | Global/local explanations and stability discussion |
| Are findings consistent across settings? | Independently analyze both datasets; conditionally compare compatible tasks | Side-by-side findings and compatibility decision |

## 3. Ownership and single-developer workflow

Updated 27 October 2026: **you and the coding assistant handle the complete
project**, including implementation, dashboard, report, slides, and submission
preparation. The earlier exclusion of report/slide authoring is superseded.
Group membership and any required contribution disclosures remain unchanged;
record actual contributions accurately.

| Owner | Responsibilities | Outputs |
| --- | --- | --- |
| Project owner, assisted by the coding assistant | Research implementation, evaluation, dashboard, testing, reproducibility, Git | Verified code, models, aggregate evidence, and runnable dashboard |
| Same working pair | Literature synthesis, report writing, citations, layout, review | Editable report, bibliography, and final PDF |
| Same working pair | Slide narrative/design, speaker notes, demo preparation | Editable deck, PDF export, and rehearsal/demo script |
| Project owner | Course requirements, final review, presentation, submission confirmation | Approved deliverables and submission receipt |

Keep `docs/TECHNICAL_HANDOFF.md` as the shared evidence index for writing and
presentation preparation; no external author assignment is required to proceed.

Run technical work sequentially: data audit -> frozen protocol -> one end-to-end baseline -> all full-feature baselines -> resource tiers -> missingness experiments -> evaluation and explanations -> prototype -> reproduction and release. Finish each milestone before expanding experiment scope. Cross-dataset transfer and larger searches remain optional.

Use a weekly milestone review and a midweek blocker check. Record decisions in `docs/DECISIONS.md`. Use small commits on `main` initially and short-lived branches for larger changes. Self-review diffs and run relevant checks before committing. Where the plan asks for a teammate reproduction check, request one from a report/slide collaborator; if unavailable, run in a clean environment yourself and explicitly record that it was not independently reproduced.

| Course week | Your technical deliverable | Report/slide handoff |
| --- | --- | --- |
| 10 | Data audit, provenance, compatibility decision, protocol | Dataset facts, citations, research question, study design |
| 11 | Reproducible full-feature baselines | Methods notes and clearly labeled preliminary baseline table |
| 12 | Tier and missingness experiments | Preliminary comparison plots and experiment definitions |
| 13 | Safety metrics, calibration, explanations, frozen selection | Error analysis, limitations, explanation figures |
| 14 | Final evaluation, prototype, reproduction instructions | Frozen tables/figures, captions, demo script, technical review of drafts |
| 15 | Clean run, code release, package checks | Verify report/slide numbers and support rehearsal |

## 4. Week 10: establish the study and audit the data

### Step 1: confirm the course requirements

Record the submission date/time/time zone, grading criteria, report template and page limit, presentation duration, required source files, collaboration rules, and any AI-use disclosure. Convert course Weeks 10ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“15 into calendar dates only after checking the course schedule.

Create a requirement-to-deliverable checklist. Confirm what is mandatory versus optional; report and slide authoring are included in our work.

### Step 2: establish the reproducible workspace

Create a Python environment compatible with the selected libraries, pin the working dependency versions, add `.gitignore`, and document environment setup. Separate raw inputs, generated outputs, reusable code, notebooks, and submission files. Exclude credentials, caches, and patient-level data from Git by default. Record data license and redistribution terms before deciding what may be packaged.

### Step 3: acquire and pin the intended datasets

- Tanzania: [the proposal's Zenodo record](https://zenodo.org/records/15309733). The record describes 8,817 pregnant women and exposes a newer-version link. Select a version deliberately and record why; do not silently substitute it.
- Bangladesh: [the proposal's Mendeley record](https://data.mendeley.com/datasets/ckhgtgdg4f/1). Its landing page describes over 6,000 validated records and a CC BY 4.0 license. The proposal's exact 6,058-row count, eight predictors, and no-missing-values claim still require a file-level audit.

For each dataset, record source URL, version/DOI, access date, filenames, checksums, license, citation, and download instructions in `data/README.md`. Preserve raw files unchanged. Do not substitute a similarly named maternal-risk dataset without documenting the scope change.

### Step 4: audit before selecting the modeling task

Produce a data dictionary and audit covering:

- Row count versus unique participants; repeated visits, identifiers, facilities, regions, and time fields.
- Target labels, class counts, how labels were assigned, and whether they were calculated from candidate predictors.
- Whether Tanzania actually supports the proposed three-class task; never invent a low/mid/high mapping simply to match Bangladesh.
- Predictor meaning, units, measurement timing, valid encodings, missingness, sentinel values, and duplicate records.
- Features unavailable at the intended prediction time, including outcomes and post-assessment variables; exclude these from the predictor set.
- Missingness by feature, facility, and class where available; distinguish absent columns from missing entries.
- Differences in populations, outcomes, measurement units, and risk definitions between datasets.

Create a compatibility matrix with one row per candidate variable and target. Document supported comparisons and reasons for exclusions. If labels are rule-derived, discuss that prediction may reproduce an existing labeling rule rather than establish prospective clinical validity.

### Step 5: literature review and experiment protocol

Review the proposal references and relevant primary studies. Build a literature matrix: task, population, data, label construction, split method, predictors, metrics, missingness handling, and limitations. Check any numerical background claims before reusing them in the report.

Write `docs/EXPERIMENT_PROTOCOL.md` before evaluating models. Specify eligibility, label mapping, feature groups, split strategy, metrics, tuning budget, seeds, and model-selection policy.

**Week 10 exit criteria:** usable data are accessible; prediction task and labels are understood; leakage risks are documented; data versions and tier definitions are frozen; rubric and responsibilities are recorded.

**Fallback:** if Tanzania lacks a compatible three-level target, document its native task and seek course guidance on the scope adjustment. Continue Bangladesh's controlled experiments and Tanzania's descriptive audit meanwhile. Do not pool incompatible targets.

## 5. Week 11: reproducible baselines

### Step 6: freeze data partitions

Use a held-out test partition and perform development only on the remaining training data. A starting choice is approximately 80% development / 20% test, with stratified cross-validation within development data when class counts permit.

Adapt this to the audit: split by participant when visits repeat; use facility-group or temporal evaluation if the intended question and available data justify it. Prevent duplicated records from crossing partitions. Keep split assignments stable across models and resource tiers. If grouping conflicts with class balance, document the compromise and class counts.

Fit imputation, scaling, feature selection, resampling, calibration, and tuning only within the appropriate training folds. Never fit preprocessing on the complete dataset. Reserve test labels for the frozen final evaluation.

### Step 7: implement shared training and evaluation code

Use pipelines that bundle preprocessing and the estimator. Encode target order explicitly. Scale where needed, use documented imputation strategies, and ensure unsupported fields cannot enter prediction inputs. Add a simple majority-class baseline to contextualize the four proposed models.

Train Logistic Regression, Decision Tree, Random Forest, and XGBoost first with simple settings, then a small, recorded tuning budget. Compare imbalance handling on development data; do not introduce oversampling before splitting.

Save configuration, seed, dataset version, split ID, fold metrics, and fitted pipeline for every run. Add focused checks for split overlap, label mapping, metric calculation, and pipeline prediction consistency.

**Week 11 exit criteria:** all four models run end-to-end; full-feature development results are reproducible; one small ablation works; no test-set tuning has occurred.

## 6. Week 12: resource constraints and availability experiments

### Step 8: define clinically interpretable measurement tiers

The following are candidate tiers for Bangladesh's proposed variables. Validate actual columns, units, and local measurement assumptions first. Define Tanzania tiers separately from its audited schema.

| Tier | Candidate measurements | Purpose |
| --- | --- | --- |
| T0: minimal | Age | Minimal-information reference |
| T1: basic observations | T0 + temperature + heart rate | Limited equipment scenario |
| T2: blood pressure available | T1 + systolic and diastolic pressure | Additional measurement equipment |
| T3: anthropometry available | T2 + BMI, if derivable/available legitimately | Expanded non-laboratory assessment |
| T4: full measured set | T3 + fasting glucose + HbA1c | Full-feature comparator |

Treat paired blood-pressure readings as a measurement group. Record equipment and workflow assumptions; feature count alone is not a monetary cost estimate. Do not assign unverified local costs. If the audit suggests a more realistic tier order, revise and freeze it before comparing outcomes.

### Step 9: separate three experiment types

1. **Structural unavailability:** remove entire feature groups from both training and evaluation, and retrain each model for each supported tier. Imputation must not restore a structurally unavailable feature.
2. **Incremental value:** remove one group from the full set, and compare adding each laboratory measurement individually. This separates a measurement's contribution from the cumulative tier ordering.
3. **Intermittent missingness:** retain the feature schema and simulate missing entries with predetermined masks and a training-fitted imputer. Start with illustrative rates such as 0%, 25%, 50%, and 75%, and several fixed mask seeds. Report whether missingness affects training and evaluation together or evaluation only. Label random masking as a simulation, not a model of actual access barriers.

Keep the same eligible evaluation records across tiers where possible. If record eligibility changes, report the change and avoid attributing population changes to measurement removal. Analyze observed Tanzania missingness separately from simulated Bangladesh missingness. Never use true evaluation labels to decide a deployable imputation or masking rule.

### Step 10: control experiment size

Start with four models across five validated tiers per dataset (up to 40 model-tier configurations before folds). Reuse a modest, equal search budget. Restrict the larger missingness and explanation analyses to a small development-selected shortlist, while retaining full baseline comparisons. Record all runs in one machine-readable results table.

**Week 12 exit criteria:** tier and ablation results are complete on development data; missingness experiments are reproducible; leading configurations and trade-offs are identified without inspecting the test set.

## 7. Week 13: safety-oriented evaluation and explanations

### Step 11: calculate metrics with explicit denominators

For a supported low/mid/high task, let `C[true, predicted]` be the confusion matrix and `N_high` the number of truly high-risk examples:

- High-risk recall = `C[high, high] / N_high`.
- Severe under-triage rate = `C[high, low] / N_high`.
- Also report `C[high, mid] / N_high` so other missed high-risk cases remain visible.
- Report macro-F1, each class's precision/recall/F1, class support, and raw plus row-normalized confusion matrices.
- If a subgroup has no high-risk examples, its high-risk recall is undefined, not zero.

Use development-fold variability and confidence intervals for key comparisons. For final held-out results, use bootstrap intervals at the independent sampling unit (participant rather than visit when appropriate). Use paired resamples for full-versus-reduced comparisons on the same examples. State sample sizes and avoid overinterpreting small differences.

### Step 12: calibration, robustness, and efficiency

Inspect high-risk reliability plots and a stated probability metric such as multiclass Brier score or log loss. If calibration is used, fit it on development data using suitable cross-validation; do not fit it on test predictions.

Review performance across facilities/regions and relevant demographic groups only where supported by available fields and adequate counts. Check sensitivity to seeds, duplicates, imputation choices, and missingness assumptions. Document unavailable subgroup information.

Measure saved pipeline size and end-to-end single-record inference latency, including preprocessing. State hardware, package versions, warm-up procedure, repeat count, and median/tail latency. Include explanation latency separately if explanations are generated during the demonstration.

### Step 13: explanations and error review

Use permutation importance and SHAP for a manageable set of selected models. Choose SHAP background records from training data and state which class and output scale the explanations represent. Show global summaries and local cases covering correct high-risk predictions, high-to-low errors, and uncertain cases where available.

Check how explanations change across tiers and seeds. Discuss correlated predictors and distinguish model attribution from causal or clinical evidence. Use ablation results, not SHAP alone, to estimate the predictive value of obtaining a measurement.

### Step 14: freeze the model-selection rule

Choose configurations using development results: prioritize high-risk recall and low severe under-triage, then consider macro-F1, calibration, availability, and efficiency. Any numeric acceptance threshold must be agreed and justified before final test evaluation; do not invent a clinically safe cutoff from these datasets.

Freeze configurations, calibration, and any confidence/abstention policy. An always-high classifier can have perfect high-risk recall, so retain precision, class balance, and confusion matrices when interpreting results. If no reduced tier is adequate for the research criteria, report that outcome rather than declaring it safe.

**Week 13 exit criteria:** selection rationale and analysis methods are frozen; all major error patterns are documented; report Methods and draft Results are ready for final numbers.

## 8. Week 14: final experiments, prototype, and drafts

### Step 15: run the frozen final evaluation

Refit selected pipelines on development data and evaluate the prespecified final comparisons once on the held-out test set. Save predictions, metrics, uncertainty estimates, figures, and exact run configuration locally. If a genuine implementation bug requires rerunning, document the bug and all changes; do not use the test results to select a better model.

Compare datasets only at the level justified by the compatibility audit. Separate side-by-side findings from true external validation. Cross-dataset transfer requires aligned predictors, units, target semantics, and a source-trained preprocessing pipeline, without target-test tuning. Omit it if these conditions cannot be met.

### Step 16: build the local inference and research dashboard

Build a local dashboard using the frozen pipelines and reusable Python modules. A dashboard is now a required project deliverable, with inference, aggregate visualizations, and usage guidance. See `DASHBOARD_PLAN.md` for scope and acceptance criteria. Keep notebooks as reproducible analysis artifacts; the dashboard provides the interactive demonstration.

The demonstration should:

- Let the user select a supported measurement scenario and enter values with explicit units.
- Validate required inputs and show which measurements are missing.
- Route only supported scenarios to their corresponding saved pipelines; do not silently fabricate unavailable measurements.
- Display predicted class, model probabilities, and a concise explanation consistent with the saved model.
- State the dataset/context, supported inputs, and research-only status without offering treatment instructions.
- Avoid storing real patient inputs; use synthetic examples for demonstrations and screenshots.

Verify normal inputs, invalid inputs, missing inputs, unsupported scenarios, and agreement between interface predictions and pipeline predictions. If no model is appropriate for a requested scenario, display that limitation clearly. Include an abstention policy only if its threshold and coverage/error trade-off were evaluated on development data.

### Step 17: write the report and presentation drafts

We own this step, including drafting, design, citations, and factual review. Use the shared evidence index and frozen artifacts. Recommended report sequence: abstract; introduction and question; related work; datasets and label provenance; methods and experimental protocol; results; explanations and error analysis; prototype; limitations and ethical considerations; conclusion; references; reproducibility appendix and contributions.

Prepare a concise presentation around: problem, research question, data, tier design, validation, principal results, safety/error trade-offs, explanation example, prototype, limitations, and conclusion. Set slide count to the allotted speaking time. Use the same frozen figures and values as the report.

**Week 14 exit criteria:** final results are frozen, prototype runs, report and slides are complete drafts, and a teammate can reproduce a representative result from the documented instructions.

## 9. Week 15: review and submission

1. Complete technical review: all tables and figures trace to saved results; metric denominators, sample sizes, captions, and dataset citations are correct.
2. Complete narrative review: claims match evidence; no clinical deployment or cross-country generalization is claimed without validation.
3. Perform a clean-environment reproduction check, including dependency installation, data acquisition instructions, a small verification run, and prototype startup.
4. Render and visually inspect final report and slides; check legibility, references, page limits, and filenames.
5. Rehearse the presentation, divide speaking roles, and prepare answers on leakage, labels, missingness assumptions, high-risk errors, and limitations.
6. Package only the files required or allowed by the rubric. Check data redistribution rights, remove credentials and unnecessary patient-level outputs, and include exact version information.
7. Freeze a submission release/commit, verify every packaged file opens, submit through the required channel, and retain a submission receipt.

Reserve the final 48 hours for verification, formatting, rehearsal, and submission. Stop optional experiments before this buffer.

## 10. Planned repository structure

This is the target structure, not a claim that these files already exist. Create directories when their work begins.

```text
resource-aware-maternal-risk/
  README.md
  AI4E_Proposal_group3 (1).pdf
  .gitignore
  requirements.txt                 # or one equivalent locked environment specification
  docs/
    PROJECT_PLAN.md
    SUBMISSION_CHECKLIST.md
    DECISIONS.md
    EXPERIMENT_PROTOCOL.md
    DATA_AUDIT.md
    DATA_DICTIONARY.csv
    LITERATURE_MATRIX.csv
    MODEL_CARD.md
  data/
    README.md
    raw/                           # immutable local inputs; ignored by default
    processed/                     # reproducible outputs; ignored by default
    splits/                        # local partition manifests; review before sharing
  configs/                         # datasets, tiers, seeds, model/search settings
  notebooks/                       # exploration and narrative analysis
  src/                             # data, preprocessing, training, evaluation, explanation code
  tests/                           # meaningful leakage, metric, and inference checks
  results/
    metrics/                       # aggregate CSV/JSON results
    figures/                       # report-ready plots
    predictions/                   # local row-level results; ignored by default
  models/                          # frozen pipelines and metadata; share only as allowed
  app/                             # local prototype and synthetic examples
  reports/                         # editable report, references, final PDF
  slides/                          # editable slides and PDF export
  submission/                      # final reviewed package
```

## 11. Submission deliverables and dependencies

These filenames are suggested and must be reconciled with the rubric.

| Deliverable | Proposed final file(s) | Depends on |
| --- | --- | --- |
| Main report | `submission/Group3_MaternalRisk_Report.pdf` | Frozen results, citations, visual review |
| Report source | `reports/` editable source and bibliography | Final report consistency |
| Presentation | `submission/Group3_MaternalRisk_Slides.pdf` plus editable deck | Approved narrative, rehearsal |
| Reproduction guide | `submission/REPRODUCE.md` | Verified setup/run instructions, runtime estimate |
| Code package | `submission/Group3_MaternalRisk_Code.zip` or required repository release | Clean source, configurations, environment specification |
| Data provenance | `data/README.md`, audit, dictionary, split-generation instructions | Acquisition and audit |
| Results evidence | Aggregate metrics and report figures | Frozen evaluation |
| Model documentation | `docs/MODEL_CARD.md` | Intended use, training context, metrics, limitations |
| Demonstration | Runnable app; optional `Group3_MaternalRisk_Demo.mp4` if required | Frozen pipeline and validated synthetic cases |
| Contributions/disclosure | `submission/CONTRIBUTIONS.md` | Team review and course policy |
| Package manifest | `submission/MANIFEST.md` | File list, dataset versions, code revision, checksums |

Critical path: requirements -> dataset/label audit -> frozen protocol -> baselines -> tier experiments -> development selection -> final evaluation -> prototype and final writing -> clean reproduction -> submission.

Writing, literature review, and prototype interface sketching can progress alongside modeling. The prototype's prediction integration must wait for a stable input schema and pipeline.

## 12. Remaining phases and immediate next actions

Phases 1–7 are complete. The sequence below governs the remaining work;
course-week labels above retain the original proposal schedule.

| Phase | Work | Completion evidence |
| --- | --- | --- |
| 7 — Dashboard and inference | Reusable inference/validation module; supported dataset/tier routing; synthetic examples; results explorer; usage guide; interface tests | Runnable local dashboard, launch guide, tested pipeline parity, demo screenshots |
| 8 — Final report | Verify literature/background claims; draft all sections; integrate final results and dashboard; citations, limitations, reproducibility, and contribution disclosure | Editable report and bibliography plus visually reviewed PDF |
| 9 — Slides and demonstration | Build narrative and editable slides from the report; speaker notes; timed demo and rehearsal questions | Editable deck, reviewed PDF, and synthetic demo script |
| 10 — Reproduction and submission | Clean-environment run; reconcile all numbers; inspect final exports; confirm rubric; create archive, manifest, and checksums | Verified reproduction guide, submission-ready package, and receipt after submission |

Current status (27 October 2026): Phase 7 is complete, including research
views, aggregate provenance checks, interaction tests, desktop/mobile browser
review, screenshots, and the demo guide. The Phase 10 technical reproduction
checks passed within their documented scope. Phases 8 and 9 await report and
slide templates. Submission packaging, archive/manifest checks, final export
checks, and upload remain explicitly deferred.

The current technical check uses an isolated dependency environment, rebuilds
audit/preparation in scratch space, compares representative development fits,
checks frozen artifact integrity and inference parity, and verifies local
startup. It does not select models again or recompute held-out predictions.
See `REPRODUCE.md` for commands and the scope of the recorded evidence.

Phase 1 acquisition and initial EDA are complete; see `DATA_AUDIT.md` and `DATA_COMPATIBILITY.md`. The downloaded Tanzania target is binary, while Bangladesh has three classes. Phase 2 has frozen separate task definitions, feature tiers, parsing rules, and grouped partitions in `EXPERIMENT_PROTOCOL.md`. Unresolved unit and label assumptions are constrained explicitly; Phases 3 and 4 have completed development-only baselines, resource tiers, ablations, and missingness experiments. Phase 5 has completed nested calibration, grouped explanations, error analysis, and frozen research comparison recipes. Phase 6 has completed frozen held-out evaluation with paired duplicate-group intervals, final pipeline artifacts, and a model card. See FINAL_FINDINGS.md. Phases 7–10 cover the dashboard, our report and slides, clean reproduction, and submission artifacts.

### Phase 5 scope decision

The optional small hyperparameter-search extension was not executed. Phases 4 and 5 retain the Phase 3 estimator settings to isolate measurement availability and calibration. This is a documented scope limitation, not a claim of optimized performance. Final recipe selection is complete under the declared development ranking; any additional search must precede and explicitly revise the frozen final evaluation plan.
