"""Load immutable source data without silently cleaning values or labels."""

from pathlib import Path
from typing import TypedDict

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


class DatasetSpec(TypedDict):
    """Source path, target, and identifiers for one pinned dataset."""

    path: str
    target: str
    identifiers: list[str]


SPECS: dict[str, DatasetSpec] = {
    "tanzania": {
        "path": "data/raw/tanzania_v1/maternal_dataset_csv.csv",
        "target": "Risk",
        "identifiers": ["SN"],
    },
    "bangladesh": {
        "path": "data/raw/bangladesh_v1/Mathernal_Risk.csv",
        "target": "Status",
        "identifiers": ["Patient ID", "Name"],
    },
}


def load_dataset(name: str, root: Path = ROOT) -> pd.DataFrame:
    """Load source data without cleaning values, headers, or labels.

    Args:
        name: Dataset key in SPECS.
        root: Repository root containing the pinned raw files.

    Returns:
        A new DataFrame with the original columns and row count.

    Raises:
        KeyError: If the dataset key is unknown.
        FileNotFoundError: If acquisition has not supplied the source file.
    """
    spec = SPECS[name]
    return pd.read_csv(Path(root) / spec["path"], low_memory=False)


def bangladesh_paper_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Flag records using the published Bangladesh exclusion rules.

    Source: https://doi.org/10.1186/s12911-026-03343-1.
    Rules reproduce the paper cohort; they are not clinical guidance.
    The input is never mutated or filtered.

    Args:
        df: Raw Bangladesh records with original header spelling.

    Returns:
        Boolean rule columns aligned with the input index.

    Raises:
        KeyError: If a required measurement column is absent.
        ValueError: If a measurement cannot be parsed numerically.
    """
    return pd.DataFrame(
        {
            "age_above_100": pd.to_numeric(df["Age"], errors="raise").gt(100),
            "temperature_outside_95_105_F": ~pd.to_numeric(
                df["Body Temperature(F) "], errors="raise"
            ).between(95, 105),
            "diastolic_below_50": pd.to_numeric(
                df["Diastolic Blood Pressure(mm Hg)"], errors="raise"
            ).lt(50),
        },
        index=df.index,
    )
