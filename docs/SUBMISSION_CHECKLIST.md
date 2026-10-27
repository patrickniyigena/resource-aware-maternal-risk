# Final submission checklist

Use this throughout the project. Suggested files are listed in [the roadmap](PROJECT_PLAN.md); the course rubric governs the actual submission.

## Course requirements

- [ ] Submission deadline and time zone recorded.
- [ ] Report template, page limit, citation style, and required source format confirmed.
- [ ] Presentation duration and required slide format confirmed.
- [ ] Code, data, model, demo, and archive requirements confirmed.
- [ ] Contribution and AI-use disclosure requirements confirmed.
- [x] Single technical owner agreed: project owner.
- [x] Report and slide drafting assigned to the project owner with coding-assistant support.
- [ ] Course milestone dates and final review schedule recorded.

## Data and study design

- [x] Exact dataset versions, URLs, checksums, licenses, and citations recorded.
- [x] Raw record counts, identifiers, schema, and missingness audited.
- [ ] Participant independence and unresolved measurement units established.
- [ ] Label construction and prediction-time feature availability documented.
- [x] Exact raw-feature duplicate groups isolated across test and CV folds.
- [ ] Confirmed participant linkage established, if available; otherwise report its absence.
- [x] Initial compatibility assessment documented; unsupported label mappings avoided.
- [x] Tier definitions and planned intermittent-missingness assumptions recorded.
- [x] Test partition and five development folds frozen.
- [x] Fold-fitted preprocessing verified during Phase 3.
- [ ] Any parameter tuning restricted to development folds.

## Experiments and interpretation

- [x] Four proposed models and a simple reference baseline evaluated on development folds.
- [x] Frozen final configurations evaluated on the held-out test set.
- [x] Full-feature, reduced-tier, and measurement-ablation experiments complete on development folds.
- [x] Missingness simulations repeatable with frozen mask rules/seeds.
- [x] Development macro-F1, high-risk recall, severe under-triage, and confusion matrices reported.
- [x] Denominators, sample sizes, class support, and uncertainty provided.
- [x] Development calibration and configured robustness analyses complete.
- [x] Development model size and inference latency measured under documented conditions.
- [x] Development grouped SHAP/permutation and representative error cases reviewed.
- [x] Research comparison recipes selected on development data and frozen before test evaluation.
- [x] Frozen recipes evaluated on the held-out test partition.
- [x] Findings distinguish label prediction from demonstrated clinical safety.
- [x] Cross-dataset claims match the compatibility and evaluation evidence.

## Dashboard and reproducibility

- [x] Saved model includes required preprocessing and label/input schema.
- [x] Supported measurement scenarios route to the correct pipelines.
- [x] Dashboard supports inference, aggregate result exploration, and usage guidance.
- [x] Development and held-out results are clearly distinguished in visualizations.
- [x] Missing models, unresolved source units, and unsupported inputs have clear behavior.
- [x] Dashboard opens locally from documented commands without storing patient inputs.
- [x] Valid, invalid, missing, and unsupported inputs checked.
- [x] Demo predictions agree with the saved pipeline.
- [x] Synthetic examples and research-only context included.
- [x] Environment versions and exact verified commands documented.
- [x] Same-owner isolated-environment check reproduced audit, preparation, and representative development fits; see `REPRODUCE.md`.
- [ ] A teammate independently reproduced a representative result in a clean environment.
- [ ] Full reproduction steps, expected outputs, runtime, and data-access limits documented.

- [x] Desktop and narrow-screen browser review, synthetic screenshots, and demo guide completed; see `DASHBOARD_DEMO.md`.

## Final documents and package

Deferred by the project owner on 27 October 2026. Report/slide templates are
pending; submission package preparation and checks are not in the current task.

- [ ] Final report PDF and editable source agree.
- [ ] Slides and report use the same frozen numbers and figures.
- [ ] All claims, references, captions, units, and limitations reviewed.
- [ ] Final report and slides visually inspected after export.
- [ ] Speaking roles assigned and presentation rehearsed.
- [ ] Model card, data provenance, contributions, and required disclosures complete.
- [ ] No credentials or unauthorized patient-level data included.
- [ ] Data/model redistribution terms respected; download instructions provided where needed.
- [ ] Required deliverables listed in a manifest with final revision and checksums.
- [ ] Archive extracts successfully and all final files open.
- [ ] Final filenames and file sizes satisfy submission rules.
- [ ] Submission uploaded through the course channel and receipt retained.
