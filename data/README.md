# Data acquisition and provenance

Both proposal-cited datasets are pinned to version 1. `manifest.json` contains exact download URLs, DOIs, access dates, byte counts, publisher checksums, and locally verified SHA-256 hashes. Tanzania has a newer record; version 1 is retained deliberately for proposal traceability. No data files are committed.

| Dataset | Source | License | Local raw file |
| --- | --- | --- | --- |
| Tanzania MHRS | https://doi.org/10.5281/zenodo.15309733 | CC BY 4.0, verified in Zenodo API metadata | `raw/tanzania_v1/maternal_dataset_csv.csv` |
| Tanzania metadata | Same record | Same record license | `raw/tanzania_v1/metadata.pdf` |
| Bangladesh | https://doi.org/10.17632/ckhgtgdg4f.1 | CC BY 4.0, verified in Mendeley API metadata | `raw/bangladesh_v1/Mathernal_Risk.csv` |

Cite Tanzania as Mwifunyi et al. (2025), Dataset for Maternal Health Risks Stratification (MHRS) in Tanzania, version 1, Zenodo. Cite Bangladesh as Hossain (2025), Maternal health risk data, version 1, Mendeley Data. Provide attribution, link the [license](https://creativecommons.org/licenses/by/4.0/), and describe modifications when sharing derived material. Raw patient-level records remain local; names and identifiers are excluded from shared outputs.

## Reproduce Phase 1

From the repository root, in a Python environment:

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

The downloader verifies existing files and refuses mismatches rather than overwriting them. The audit writes aggregate profiles under `results/audit/`. The notebook runner executes `notebooks/01_data_audit_eda.ipynb` and saves its outputs in place; plots go to `results/figures/`.

Tested with Python 3.14.7 and the pinned versions. The notebook is also editable/runnable in VS Code with that Python kernel. No cleaning, train/test split, imputation, or model fitting occurs in Phase 1. The Bangladesh paper filter is evaluated in memory only; the original CSV remains unchanged.

## Metadata sources

- https://zenodo.org/api/records/15309733
- https://data.mendeley.com/public-api/datasets/ckhgtgdg4f (returned version 1 when acquired)
- https://data.mendeley.com/public-api/datasets/ckhgtgdg4f/files?folder_id=root&version=1
- Bangladesh paper: https://doi.org/10.1186/s12911-026-03343-1

See `docs/DATA_AUDIT.md` for findings and `docs/DATA_COMPATIBILITY.md` for unresolved definitions. The column profile is a complete structural inventory, not an author-validated clinical dictionary.
