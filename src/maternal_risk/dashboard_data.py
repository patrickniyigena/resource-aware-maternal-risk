"""Read verified aggregate evidence without requiring private local artifacts.

Any is limited to heterogeneous provenance JSON. Fingerprints detect changes
relative to trusted repository metadata; they are not cryptographic signatures.
"""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.provenance import text_sha256

TABLES = {
    "metrics": "results/final/metrics.json",
    "intervals": "results/final/intervals.csv",
    "reliability": "results/final/reliability.csv",
    "resources": "results/final/resources.csv",
    "tiers": "results/resources/summary.csv",
    "missingness": "results/resources/missingness_summary.csv",
    "shap": "results/review/shap_folds.csv",
    "permutation": "results/review/permutation_folds.csv",
    "stability": "results/review/background_stability.csv",
}


def _verify_inputs(metadata: dict[str, Any], root: Path, key: str) -> None:
    for relative, expected in metadata[key].items():
        # Public clones omit private course documents. If present locally,
        # still verify them; public code, configs, and results are mandatory.
        if (
            Path(relative).parts[0] == "docs"
            and not (root / relative).exists()
        ):
            continue
        if text_sha256(root / relative) != expected:
            raise ValueError(f"Evidence provenance changed: {relative}")


def load_evidence(
    name: str,
    dataset: str,
    root: Path = ROOT,
) -> pd.DataFrame:
    """Verify provenance and read one dataset's aggregate table.

    Args:
        name: Allowlisted table identifier from TABLES.
        dataset: Tanzania or Bangladesh; never combine their tasks.
        root: Trusted repository checkout with aggregate results.

    Returns:
        A new filtered DataFrame. No models or row-level data are opened.

    Raises:
        ValueError: For unsupported choices or changed evidence fingerprints.
        FileNotFoundError: If required shared artifacts are missing.
    """
    if name not in TABLES or dataset not in {"tanzania", "bangladesh"}:
        raise ValueError("Unsupported evidence table or dataset")
    final = json.loads((root / "results/final/metadata.json").read_bytes())
    _verify_inputs(final, root, "inputs")
    relative = TABLES[name]
    payload = (root / relative).read_bytes()
    if relative.startswith("results/final/"):
        expected = final["outputs"][relative]
        actual = hashlib.sha256(payload).hexdigest()
    else:
        review = json.loads(
            (root / "results/review/calibration_metadata.json").read_bytes()
        )
        _verify_inputs(review, root, "input_and_code_sha256")
        if relative.startswith("results/resources/"):
            metadata_path = "results/resources/run_metadata.json"
        else:
            metadata_path = "results/review/explanation_metadata.json"
        metadata = json.loads((root / metadata_path).read_bytes())
        _verify_inputs(metadata, root, "input_and_code_sha256")
        expected = metadata["output_sha256"][Path(relative).name]
        actual = hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()
    if actual != expected:
        raise ValueError(f"Evidence checksum differs: {relative}")
    frame = (
        pd.DataFrame(json.loads(payload))
        if relative.endswith(".json")
        else pd.read_csv(io.BytesIO(payload))
    )
    return frame.loc[frame["dataset"].eq(dataset)].reset_index(drop=True)


def explanation_summary(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Average seeds/repeats within folds, then summarize across folds.

    Args:
        frame: Verified rows for one dataset and selected model stratum.
        metric: SHAP magnitude or permutation-effect column.

    Returns:
        Group-level mean, sample fold SD, and number of contributing folds.
        Fold SD is descriptive variability, not a confidence interval.
    """
    folds = frame.groupby(["group", "fold"], as_index=False)[metric].mean()
    return (
        folds.groupby("group")[metric]
        .agg(["mean", "std", "count"])
        .rename(columns={"count": "folds"})
        .sort_values("mean", ascending=False)
    )
