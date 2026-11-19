# Midterm report

The editable report is `main.tex`; the delivery PDF is `Group3_AI4E_MidtermReport.pdf`.
`main.pdf` is the local compilation output; both currently contain the same report.
`references.bib` contains the six cited sources. `template_original.tex`
preserves the provided template before drafting. The original font size,
margins, line spacing, seven section titles, and reference-page break remain.

The report is dated 15 November 2026. Names, Andrew IDs, group number, and
project title come from the supplied Group 3 proposal. Completed work is
reported from repository evidence rather than inferred from the proposal.

## Build

Run from this directory (MiKTeX or another LaTeX distribution):

```powershell
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf Group3_AI4E_MidtermReport.pdf
```

For Overleaf, upload `main.tex`, `references.bib`, and `figures/`, and set
`main.tex` as the main document. The figure is generated from saved preparation aggregates; no private data
are included. From the repository root, regenerate both vector PDF and
300-dpi PNG with `.venv\Scripts\python scripts/make_midterm_figure.py`.
The plotting function lives in `src/maternal_risk/report_figures.py`.

## Evidence map

| Report content | Repository evidence |
| --- | --- |
| Raw shape, duplicate counts, numeric glucose | `../DATA_AUDIT.md`, `../../results/audit/` |
| Prepared labels, missing values, partitions | `../../results/protocol/v1_summary.json`, `../EXPERIMENT_PROTOCOL.md` |
| EDA figure | `../../results/protocol/v1_summary.json`; `../../scripts/make_midterm_figure.py` |
| Baseline mean and fold SD | `../../results/baselines/summary.csv`, `../BASELINE_RESULTS.md` |
| Held-out numbers and paired intervals | `../../results/final/`, `../FINAL_RESULTS.md`, `../FINAL_FINDINGS.md` |
| Dashboard validation | `../DASHBOARD_DEMO.md`, `../../results/figures/dashboard/verification.json` |
| Limited reproduction scope | `../REPRODUCE.md`, `../../results/reproduction/verification.json` |

Related-work claims were checked against the cited publisher pages. The
Tanzania routine-care study in Related Work uses a different cohort from MHRS.
The report presents development fold SD, not confidence intervals. Held-out
results and dashboard verification are final-report material. No modeling
experiments were rerun while writing this report.

## Review before course submission

- Confirm the report date, team spelling/IDs, and course-week milestones.
- The responsibilities in Table 3 are proposed review assignments, not claims
  about contributions already made by individual teammates.
- Check the course's AI-use disclosure requirements and add any required
  declaration. AI assistance was used in drafting and repository development.
- Confirm any instructor-specific additions. This draft has four content pages
  and one separate reference page, with all pages visually reviewed and no
  unresolved citations or overfull/underfull boxes in the final LaTeX log.

This work creates the midterm report only. Final slides, final report templates,
and submission-package preparation/checks remain separate tasks. Nothing has
been submitted to Canvas.

## Rubric revision

The introduction ends with the project being built. Related Work connects
three studies to design choices. Methodology explicitly links supervised
classification, decision trees, bagging, and boosting to the tabular task and
justifies each metric. All three tables and the EDA figure are referenced
in the text. The final PDF has four content pages plus one reference page
and uses the required Group3_AI4E_MidtermReport.pdf filename.

## Midterm scope and team plan

The midterm narrative now focuses on audit, preparation, and development
baselines. Detailed calibration, explanation, held-out, and prototype results
are omitted for inclusion in the final report. This editorial scope does not
change the repository experiment history or claim those artifacts do not exist.
Prince leads explainability after midterm review. Table 3 proposes Ethel for
data/literature, Patrick for modeling/integration, Dagemawi for evaluation,
and Yannick for slides/demo coordination; the team should confirm these
remaining assignments. Earlier evidence-map rows for held-out and dashboard
results identify final-report material rather than current midterm claims.

## Team feedback revision (15 November)

The problem statement now defines the measurement-removal question, inputs,
outputs, fixed-fold comparators, and success metrics. Methodology specifies
five-fold fitting, baseline parameters, measurement tiers, masking, and
selection. The replacement two-panel EDA figure shows prepared class balance
and pre-imputation missingness for the six shared measurement types. Tanzania
has no middle class; zero-width middle-class bars are not invented records.
Its one missing age is displayed as <0.1%, rather than rounded to zero.
The original aggregate evidence and notebooks are unchanged.

## Approved wording update (19 November)

The problem statement now uses the approved two-paragraph wording focused on
accurate maternal-risk classification from limited measurements while minimizing
missed high-risk cases. Both PDFs and the Overleaf ZIP were rebuilt; the report
remains four content pages plus references, with no LaTeX layout or citation
warnings. The title-block date is unchanged.
