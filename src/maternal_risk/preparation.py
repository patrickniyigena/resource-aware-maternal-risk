"""Prepare explicit feature sets without learning from held-out data."""

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import pandas as pd

from maternal_risk.data import SPECS, bangladesh_paper_flags


class TaskConfig(TypedDict):
    """Dataset-specific label encoding and allowed measurements."""

    id_column: str
    labels: dict[str, int]
    numeric_columns: dict[str, str]
    tiers: dict[str, list[str]]


@dataclass
class PreparedData:
    """Local row-level tables and publishable transformation counts."""

    features: pd.DataFrame
    metadata: pd.DataFrame
    exclusions: pd.DataFrame
    invalidated_counts: dict[str, int]


def prepare_data(
    raw: pd.DataFrame, dataset: str, config: TaskConfig
) -> PreparedData:
    """Apply fixed, label-independent eligibility and parsing rules.

    Args:
        raw: Unmodified source records with original headers.
        dataset: Dataset key in SPECS.
        config: Versioned input allowlist and label mapping.

    Returns:
        Numeric features, local IDs/labels/duplicate groups, excluded IDs
        with reasons, and counts newly set to missing. No imputation,
        scaling, or learned filtering occurs.

    Raises:
        ValueError: If IDs or labels are missing, duplicated, or unknown.
        KeyError: If configured source columns are absent.
    """
    spec = SPECS[dataset]
    ids = raw[config["id_column"]]
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Source record IDs must be unique and nonmissing")
    if not raw[spec["target"]].isin(config["labels"]).all():
        raise ValueError("Source contains missing or unrecognized labels")
    # Future fields identify duplicate copies only, never model inputs.
    source_features = raw.drop(columns=[*spec["identifiers"], spec["target"]])
    groups = pd.util.hash_pandas_object(source_features, index=False)
    eligible = pd.Series(True, index=raw.index)
    reasons = pd.Series("", index=raw.index, dtype="string")
    if dataset == "bangladesh":
        flags = bangladesh_paper_flags(raw)
        eligible = ~flags.any(axis=1)
        reasons = flags.apply(lambda row: ";".join(flags.columns[row]), axis=1)
    cohort = raw.loc[eligible]
    features = pd.DataFrame(index=cohort.index)
    for canonical, source in config["numeric_columns"].items():
        features[canonical] = pd.to_numeric(
            cohort[source], errors="coerce"
        ).astype(float)
    if dataset == "tanzania":
        pairs = (
            cohort["blood_pressure_v1"]
            .astype("string")
            .str.extract(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
        )
        features["systolic_mmhg"] = pd.to_numeric(pairs[0]).astype(float)
        features["diastolic_mmhg"] = pd.to_numeric(pairs[1]).astype(float)
    before = features.notna().sum()
    features = features.where(np.isfinite(features) & features.gt(0))
    features.loc[features["age"].gt(100), "age"] = np.nan
    bad_bp = features["systolic_mmhg"].le(features["diastolic_mmhg"])
    features.loc[bad_bp, ["systolic_mmhg", "diastolic_mmhg"]] = np.nan
    invalidated = (before - features.notna().sum()).astype(int).to_dict()
    metadata = pd.DataFrame(
        {
            "record_id": ids.loc[eligible].astype(str),
            "target": cohort[spec["target"]].map(config["labels"]),
            "duplicate_group": groups.loc[eligible].astype(str),
        }
    )
    order = metadata.sort_values("record_id", kind="stable").index
    exclusions = pd.DataFrame(
        {
            "record_id": ids.loc[~eligible].astype(str),
            "reason": reasons.loc[~eligible],
        }
    ).reset_index(drop=True)
    return PreparedData(
        features=features.loc[order].reset_index(drop=True),
        metadata=metadata.loc[order].reset_index(drop=True),
        exclusions=exclusions,
        invalidated_counts={str(k): int(v) for k, v in invalidated.items()},
    )
