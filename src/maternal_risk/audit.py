"""Aggregate EDA shared by the notebook, CLI, and a future dashboard.

Exports exclude patient names, row IDs, predictions, and free-text samples.
Zero and 'no' are not globally converted to missing values.
"""

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from .data import ROOT, SPECS, bangladesh_paper_flags, load_dataset

MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "nan",
    "null",
    "none",
    "not_checked",
    "not checked",
    "not done",
    "unknown",
}


def normalized_missing(series: pd.Series) -> pd.Series:
    """Identify nulls and explicit missing tokens without changing values.

    Args:
        series: Source values; zero, "no", and "negative" remain present.

    Returns:
        A boolean mask aligned with the source index.
    """
    text = series.astype("string").str.strip().str.lower()
    return series.isna() | text.isin(MISSING_TOKENS)


def field_role(dataset: str, column: str) -> str:
    """Screen a column for timing and leakage review.

    This heuristic is not an approved modeling feature allowlist.

    Args:
        dataset: Dataset key in SPECS.
        column: Original source column name.

    Returns:
        A review category for identifiers, targets, or candidate fields.

    Raises:
        KeyError: If the dataset is unknown.
    """
    spec = SPECS[dataset]
    if column == spec["target"]:
        return "target"
    if column in spec["identifiers"]:
        return "identifier_exclude"
    if dataset == "bangladesh":
        return "candidate_measurement"
    if column.endswith("_p"):
        return "post_delivery_exclude"
    match = re.search(r"_v([1-8])$", column)
    if match:
        if int(match.group(1)) > 1:
            return "later_visit_exclude_for_first_visit"
        if "action" in column or column.startswith("bp_is_greater"):
            return "first_visit_action_or_derived_review"
        return "first_visit_review"
    # CSV sections follow baseline, visits, delivery, then postpartum.
    return "baseline_or_delivery_review"


def profile_columns(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Calculate aggregate missingness, numeric ranges, and field roles.

    Args:
        df: Unmodified source records.
        dataset: Dataset key used to identify excluded identifiers.

    Returns:
        One row per column, without patient values or free-text samples.
        Identifier ranges are suppressed. Numeric ranges are descriptive,
        not physiological validity checks.

    Raises:
        TypeError: If a column name is not a string.
    """
    rows = []
    for column in df:
        if not isinstance(column, str):
            raise TypeError("Column names must be strings from a CSV header")
        series = df[column]
        missing = normalized_missing(series)
        numeric = pd.to_numeric(
            series.astype("string").str.strip().mask(missing), errors="coerce"
        )
        identifier = column in SPECS[dataset]["identifiers"]
        rows.append(
            {
                "dataset": dataset,
                "column": column,
                "dtype": str(series.dtype),
                "role_screen": field_role(dataset, column),
                "missing_raw": int(series.isna().sum()),
                "missing_normalized": int(missing.sum()),
                "missing_pct": round(float(missing.mean() * 100), 4),
                "unique_nonmissing": int(series.nunique(dropna=True)),
                "numeric_count": int(numeric.notna().sum()),
                "other_nonmissing_count": int(
                    (~missing & numeric.isna()).sum()
                ),
                "numeric_min": None
                if identifier or not numeric.notna().any()
                else float(numeric.min()),
                "numeric_max": None
                if identifier or not numeric.notna().any()
                else float(numeric.max()),
                "unit_status": (
                    "See docs/DATA_COMPATIBILITY.md; "
                    "not inferred automatically"
                ),
            }
        )
    return pd.DataFrame(rows)


def duplicate_summary(df: pd.DataFrame, dataset: str) -> dict[str, int]:
    """Count duplicate records and conflicting labels across full features.

    Args:
        df: Source records containing the target and identifier columns.
        dataset: Dataset key defining target and identifier exclusions.

    Returns:
        Excess duplicate counts and the number of feature groups whose
        labels conflict. Matching features do not prove patient identity.
    """
    spec = SPECS[dataset]
    non_id = df.drop(columns=spec["identifiers"])
    features = non_id.drop(columns=spec["target"])
    repeated = features.duplicated(keep=False)
    # Group only repeated vectors to avoid a wide all-row groupby.
    conflicts = 0
    if repeated.any():
        conflicts = int(
            non_id.loc[repeated]
            .groupby(list(features.columns), dropna=False)[spec["target"]]
            .nunique()
            .gt(1)
            .sum()
        )
    return {
        "exact_duplicate_rows_excess": int(df.duplicated().sum()),
        "duplicate_nonidentifier_rows_excess": int(non_id.duplicated().sum()),
        "duplicate_feature_rows_excess": int(features.duplicated().sum()),
        "conflicting_label_feature_groups": conflicts,
    }


def summarize(df: pd.DataFrame, dataset: str) -> dict[str, Any]:
    """Summarize source structure and dataset-specific audit checks.

    Args:
        df: Raw source records; no records are modified or removed.
        dataset: Dataset key in SPECS.

    Returns:
        A JSON-compatible mapping of counts and nested audit results.
        The heterogeneous serialization boundary intentionally uses Any.
    """
    spec = SPECS[dataset]
    out: dict[str, Any] = {
        "rows": len(df),
        "columns": len(df.columns),
        "target": spec["target"],
        "class_counts": {
            str(k): int(v)
            for k, v in df[spec["target"]].value_counts(dropna=False).items()
        },
        "missing_cells_raw": int(df.isna().sum().sum()),
        "all_missing_columns": df.columns[df.isna().all()].tolist(),
        "identifier_unique_counts": {
            c: int(df[c].nunique()) for c in spec["identifiers"]
        },
        **duplicate_summary(df, dataset),
    }
    if dataset == "bangladesh":
        flags = bangladesh_paper_flags(df)
        keep = ~flags.any(axis=1)
        out["paper_filter_check"] = {
            "rules": {k: int(v) for k, v in flags.sum().items()},
            "excluded_union": int((~keep).sum()),
            "retained": int(keep.sum()),
            "retained_class_counts": {
                str(k): int(v)
                for k, v in df.loc[keep, spec["target"]].value_counts().items()
            },
        }
    else:
        bp = (
            df["blood_pressure_v1"]
            .astype("string")
            .str.strip()
            .str.extract(r"^(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)$")
        )
        out["first_visit_bp_pair_parseable"] = int(
            bp.notna().all(axis=1).sum()
        )
        out["screening_flags_not_cleaning_rules"] = {
            "age_above_60": int(
                pd.to_numeric(df.age, errors="coerce").gt(60).sum()
            ),
            "height_nonpositive": int(
                pd.to_numeric(df.height_cm, errors="coerce").le(0).sum()
            ),
            "weight_above_300": int(
                pd.to_numeric(df.weight_kg, errors="coerce").gt(300).sum()
            ),
        }
    return out


def missing_by_class(
    df: pd.DataFrame, dataset: str, columns: Sequence[str]
) -> pd.DataFrame:
    """Calculate measurement availability within each observed class.

    Args:
        df: Source records containing the target and requested columns.
        dataset: Dataset key defining the target column.
        columns: Measurements to profile, in output order.

    Returns:
        Aggregate class counts and availability counts for each column.
        Numeric availability does not establish measurement validity.
    """
    records = []
    target = SPECS[dataset]["target"]
    for label, group in df.groupby(target, dropna=False):
        for column in columns:
            numeric = pd.to_numeric(group[column], errors="coerce")
            records.append(
                {
                    "dataset": dataset,
                    "class": str(label),
                    "column": column,
                    "class_n": len(group),
                    "missing_raw": int(group[column].isna().sum()),
                    "missing_normalized": int(
                        normalized_missing(group[column]).sum()
                    ),
                    "numeric_available": int(numeric.notna().sum()),
                }
            )
    return pd.DataFrame(records)


def run_audit(root: Path = ROOT) -> dict[str, Any]:
    """Write reproducible aggregate profiles for both pinned datasets.

    Args:
        root: Repository root containing data/raw and results directories.

    Returns:
        Dataset-keyed summary mappings also saved as summary.json.

    Raises:
        FileNotFoundError: If a raw source file is unavailable.
        OSError: If an aggregate output cannot be written.
    """
    root = Path(root)
    output = root / "results/audit"
    output.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    profiles: list[pd.DataFrame] = []
    class_profiles: list[pd.DataFrame] = []
    for name in SPECS:
        df = load_dataset(name, root)
        summaries[name] = summarize(df, name)
        profiles.append(profile_columns(df, name))
        columns = (
            [
                "age",
                "height_cm",
                "weight_kg",
                "blood_pressure_v1",
                "body_temperature_v1",
                "pulse_rate_v1",
                "hemoglobin_check_result_v1",
                "blood_sugar_result_v1",
            ]
            if name == "tanzania"
            else list(
                df.drop(
                    columns=[
                        *SPECS[name]["identifiers"],
                        SPECS[name]["target"],
                    ]
                ).columns
            )
        )
        class_profiles.append(missing_by_class(df, name, columns))
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pd.concat(profiles, ignore_index=True).to_csv(
        output / "column_profiles.csv", index=False
    )
    pd.concat(class_profiles, ignore_index=True).to_csv(
        output / "missingness_by_class.csv", index=False
    )
    return summaries
