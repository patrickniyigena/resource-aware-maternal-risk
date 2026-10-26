"""Load immutable source data without silently cleaning values or labels."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    "tanzania": {"path": "data/raw/tanzania_v1/maternal_dataset_csv.csv", "target": "Risk", "identifiers": ["SN"]},
    "bangladesh": {"path": "data/raw/bangladesh_v1/Mathernal_Risk.csv", "target": "Status", "identifiers": ["Patient ID", "Name"]},
}

def load_dataset(name, root=ROOT):
    """Retain raw header spelling, strings, and missingness; never drop rows."""
    spec = SPECS[name]
    return pd.read_csv(Path(root) / spec["path"], low_memory=False)

def bangladesh_paper_flags(df):
    """Reproduce published exclusion rules for audit only, not clinical advice.

    Source: https://doi.org/10.1186/s12911-026-03343-1
    This returns flags and does not modify/drop source records.
    """
    return pd.DataFrame({
        "age_above_100": pd.to_numeric(df["Age"], errors="raise").gt(100),
        "temperature_outside_95_105_F": ~pd.to_numeric(df["Body Temperature(F) "], errors="raise").between(95, 105),
        "diastolic_below_50": pd.to_numeric(df["Diastolic Blood Pressure(mm Hg)"], errors="raise").lt(50),
    }, index=df.index)
