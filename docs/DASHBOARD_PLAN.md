# Phase 7: inference and research dashboard

Status: complete, 27 October 2026. All four stages below are implemented and
verified. See `app/README.md` for launch instructions and verification scope,
and `docs/DASHBOARD_DEMO.md` for the demonstration and browser checks.

## Purpose and scope

Provide a local educational dashboard that demonstrates the frozen models,
explains measurement-availability trade-offs, and helps readers explore the
study. Reuse the existing Python package, saved pipelines, and aggregate
results. No new training, test-set tuning, or hosted deployment is required.
Choose and pin the interface dependencies during implementation.

## Views

| View | User workflow | Evidence/source |
| --- | --- | --- |
| Overview and usage | Understand the question, dataset-specific labels, supported scenarios, and a step-by-step synthetic walkthrough | Study protocol, model card, usage examples |
| Inference | Select dataset and full/reduced recipe, load a synthetic example or enter supported values, inspect class probabilities and predicted label | Frozen pipelines in models/final_v1 and their schemas |
| Results explorer | Select dataset, tier/comparison, and metric; inspect uncertainty, confusion matrices, calibration, missingness experiments, and computational resources | Saved aggregate results from Phases 3-6 |
| Model interpretation and limitations | Inspect existing grouped importance/explanation findings and understand their limits | Phase 5 aggregates, audit, and final findings |

Keep developmental fold summaries separate from final held-out results.
Explain reduced-minus-full differences and their uncertainty. Do not imply
that aggregate feature importance explains a particular new input. Per-input
attributions are optional and require separate fidelity and runtime checks.

## Implementation boundaries

- Put model loading, schema validation, routing, and inference in reusable,
  typed modules under `src/maternal_risk/`; keep UI composition in `app/`.
- Use the four frozen dataset/full/reduced recipes. Show the selected model
  and required measurement groups; reject unsupported combinations explicitly.
- Preserve dataset-specific units and label order. Unknown source units must
  be clearly identified, with synthetic/source-scale examples; do not invent
  clinical unit conversions or mix Bangladesh and Tanzania inputs.
- Distinguish an omitted measurement from a zero value. Follow existing
  preprocessing rules; document invalid/nonfinite values and unsupported input
  handling. No silently inferred diagnoses, treatments, or clinical thresholds.
- Show probabilities as model estimates, not guaranteed clinical confidence.
  Retain research-only context and the known limitations near the output.
- Load only trusted local model artifacts and verify their provenance. If models
  are absent, keep aggregate exploration usable and show setup instructions for
  inference; do not silently train inside the dashboard.
- Keep entered values in the current session only. Use synthetic cases for
  demos/screenshots, with no patient identifiers, input persistence, or telemetry.
- Reuse saved aggregate tables for charts and accessible tabular alternatives.
  Show sample sizes, units, metric definitions, and development/test provenance.

## Implementation stages and acceptance criteria

1. **Inference foundation:** document schema and missing-value handling; validate
   routing, class order, model integrity, and direct-pipeline prediction parity.
2. **Dashboard interface:** implement the four views, synthetic examples,
   readable charts/tables, useful empty/error states, and a clear reset action.
3. **Verification:** test valid, invalid, missing, and unsupported inputs;
   missing/corrupted model artifacts; dataset isolation; and result fidelity.
   Run existing lint, formatting, typing, and relevant tests. Visually inspect
   the dashboard and exercise the synthetic workflow end to end.
4. **Handoff to writing:** provide launch instructions, required artifacts,
   screenshots using synthetic examples, and a short demo script. Update the
   model card and checklist with implemented behavior, not planned capabilities.

Done means the local dashboard starts from documented commands, reproduces
saved-pipeline predictions, presents traceable aggregate evidence, and supports
a complete synthetic demonstration. Report (Phase 8) and slides (Phase 9) use
these verified screenshots and the same frozen numbers. The technical portion
of Phase 10 has passed within the scope in REPRODUCE.md; final documents and
submission-package preparation/checks remain deferred.
