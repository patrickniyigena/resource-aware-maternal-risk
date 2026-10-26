"""Verify Phase 4 provenance, development coverage, and reference agreement."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.modeling import load_development
from maternal_risk.provenance import text_sha256


def verify_resource_outputs(root: Path = ROOT) -> dict[str, int]:
    """Check aggregate fingerprints and all local OOF prediction files.

    Args:
        root: Repository containing a completed Phase 4 run and local OOFs.

    Returns:
        Counts of verified OOF files and full-feature baseline comparisons.

    Raises:
        ValueError: If output provenance, class schema, or coverage differs.
        AssertionError: If full-feature predictions differ from Phase 3.
        FileNotFoundError: If required local audit evidence is missing.
    """
    output = root / "results/resources"
    metadata = json.loads((output / "run_metadata.json").read_bytes())
    if metadata["test_predictions_generated"]:
        raise ValueError("Phase 4 must not contain test predictions")
    for relative, expected in metadata["input_and_code_sha256"].items():
        if text_sha256(root / relative) != expected:
            raise ValueError(f"Experiment input/code changed: {relative}")
    for relative, expected in metadata["output_sha256"].items():
        if text_sha256(output / relative) != expected:
            raise ValueError(f"Experiment output changed: {relative}")
    summary = pd.read_csv(output / "summary.csv")
    folds = pd.read_csv(output / "fold_metrics.csv")
    if len(folds) != metadata["fold_fits"]:
        raise ValueError("Fold fit count differs")
    checked = 0
    references = 0
    for dataset in summary["dataset"].unique():
        data = load_development(dataset, root)
        expected_columns = [f"probability_{label}" for label in data.classes]
        selected = summary.loc[summary["dataset"].eq(dataset)]
        for row in selected.itertuples(index=False):
            path = (
                root
                / f"results/predictions/resources_v1/{dataset}"
                / f"{row.scenario}_{row.model}.csv"
            )
            local = pd.read_csv(
                path, dtype={"record_id": str, "duplicate_group": str}
            )
            for column in data.metadata:
                pd.testing.assert_series_equal(
                    local[column], data.metadata[column]
                )
            if [
                c for c in local if str(c).startswith("probability_")
            ] != expected_columns:
                raise ValueError("OOF probability class schema differs")
            values = local[expected_columns].to_numpy()
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError("OOF probabilities are invalid")
            np.testing.assert_allclose(
                values.sum(axis=1), 1, rtol=0, atol=1e-6
            )
            if not local["prediction"].isin(data.classes).all():
                raise ValueError("OOF predictions contain unknown classes")
            if row.scenario in [data.tier, "missing_reference"]:
                baseline = pd.read_csv(
                    root
                    / "results/predictions/baseline_v1"
                    / f"{dataset}_{row.model}.csv",
                    dtype={"record_id": str, "duplicate_group": str},
                )
                pd.testing.assert_frame_equal(
                    local, baseline, check_exact=False, atol=1e-12, rtol=1e-12
                )
                references += 1
            checked += 1
    return {"oof_files": checked, "baseline_agreements": references}
