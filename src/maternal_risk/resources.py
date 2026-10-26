"""Define structural availability and reproducible missingness experiments."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from maternal_risk.data import SPECS, load_dataset
from maternal_risk.modeling import DevelopmentData


@dataclass(frozen=True)
class Scenario:
    """One feature schema and missingness condition on frozen records."""

    name: str
    family: str
    columns: tuple[str, ...]
    mode: str = "none"
    rate: float = 0.0
    mask_seed: int = 0


def structural_scenarios(
    tiers: dict[str, list[str]], groups: dict[str, list[str]]
) -> list[Scenario]:
    """Create all tiers, full-set group removals, and individual lab additions.

    Args:
        tiers: Ordered frozen tiers, ending in the full feature set.
        groups: Disjoint measurement groups covering the full feature set.

    Returns:
        Named scenarios. Intentional schema aliases retain their distinct
        scientific comparisons; they use identical estimator seeds.

    Raises:
        ValueError: If groups do not partition the full feature schema.
    """
    full = list(tiers.values())[-1]
    grouped = [column for columns in groups.values() for column in columns]
    if len(set(grouped)) != len(grouped) or set(grouped) != set(full):
        raise ValueError("Measurement groups must partition the full schema")
    scenarios = [
        Scenario(tier, "tier", tuple(columns))
        for tier, columns in tiers.items()
    ]
    scenarios.extend(
        Scenario(
            f"without_{group}",
            "ablation",
            tuple(column for column in full if column not in removed),
        )
        for group, removed in groups.items()
    )
    laboratories = [group for group in ["hba1c", "glucose"] if group in groups]
    lab_columns = {
        column for group in laboratories for column in groups[group]
    }
    for group in laboratories:
        columns = tuple(
            column
            for column in full
            if column not in lab_columns or column in groups[group]
        )
        scenarios.append(Scenario(f"add_{group}", "laboratory", columns))
    scenarios.append(Scenario("retain_source_bp", "sensitivity", tuple(full)))
    return scenarios


def mask_measurements(
    features: pd.DataFrame,
    groups: dict[str, list[str]],
    rate: float,
    seed: int,
) -> pd.DataFrame:
    """Mask measurement groups without inspecting labels or mutating inputs.

    Args:
        features: Development rows in frozen order, before fold selection.
        groups: Disjoint measurement groups covering the input columns.
        rate: Independent Bernoulli masking probability per row/group.
        seed: Mask seed, independent of model and fold. Shared draws yield
            nested masks as rate increases. BP columns share one draw.

    Returns:
        A copy with sampled observed measurements replaced by NaN. Existing
        NaNs remain missing. The realized masked fraction may differ from rate.

    Raises:
        ValueError: If rate is invalid or groups do not partition columns.
    """
    if not np.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError(
            "Masking rate must be finite and between zero and one"
        )
    columns = [column for group in groups.values() for column in group]
    if len(set(columns)) != len(columns) or set(columns) != set(features):
        raise ValueError("Mask groups must partition input columns")
    masked = features.copy(deep=True)
    for group, names in groups.items():
        # Stable group-specific streams do not depend on dictionary order.
        digest = hashlib.sha256(group.encode("utf-8")).digest()
        salt = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(np.random.SeedSequence([seed, salt]))
        selected = rng.random(len(features)) < rate
        masked.loc[selected, names] = np.nan
    return masked


def select_shortlist(
    summary: pd.DataFrame, margin: float, count: int
) -> list[str]:
    """Select model families using the frozen full-feature development rule.

    Args:
        summary: Phase 3 summary for exactly one dataset.
        margin: Required macro-F1 improvement over the majority baseline.
        count: Maximum number of eligible families to retain.

    Returns:
        Ranked model names. An empty result means none qualify; no fallback
        is invented. Six-decimal ties use size then model name.

    Raises:
        ValueError: If the dataset or majority baseline is ambiguous.
    """
    if summary["dataset"].nunique() != 1 or count < 1 or margin < 0:
        raise ValueError("Provide one dataset and a valid selection budget")
    dummy = summary.loc[summary["model"].eq("dummy"), "macro_f1_mean"]
    if len(dummy) != 1 or summary["model"].duplicated().any():
        raise ValueError("Expected exactly one row per model and one dummy")
    candidates = summary.loc[
        summary["macro_f1_mean"].ge(float(dummy.iloc[0]) + margin)
        & summary["model"].ne("dummy")
    ].copy()
    metrics = [
        "high_risk_recall_mean",
        "severe_under_triage_mean",
        "macro_f1_mean",
    ]
    candidates[metrics] = candidates[metrics].round(6)
    return (
        candidates.sort_values(
            [*metrics, "pipeline_bytes_mean", "model"],
            ascending=[False, True, False, True, True],
        )["model"]
        .head(count)
        .tolist()
    )


def restore_source_pressures(
    dataset: str, data: DevelopmentData, root: Path
) -> pd.DataFrame:
    """Restore only positive source BP pairs removed by the ordering rule.

    Args:
        dataset: Frozen dataset key.
        data: Verified development-only rows and record IDs.
        root: Repository containing source data and frozen checksum report.

    Returns:
        Development feature copy retaining systolic <= diastolic pairs.
        Other parsing, eligibility, and missingness rules remain unchanged.

    Raises:
        ValueError: If source checksum verification fails.
    """
    report = json.loads(
        (root / "results/protocol/v1_summary.json").read_bytes()
    )
    relative = SPECS[dataset]["path"]
    if (
        hashlib.sha256((root / relative).read_bytes()).hexdigest()
        != report["source_sha256"][relative]
    ):
        raise ValueError("Raw source checksum differs")
    protocol = json.loads((root / "configs/protocol_v1.json").read_bytes())
    task = protocol["datasets"][dataset]
    raw = load_dataset(dataset, root)
    raw.index = raw[task["id_column"]].astype(str)
    # Subset to development IDs before parsing or evaluating source values.
    raw = raw.loc[data.metadata["record_id"]].reset_index(drop=True)
    if dataset == "tanzania":
        pairs = (
            raw["blood_pressure_v1"]
            .astype("string")
            .str.extract(r"^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$")
        )
        systolic = pd.to_numeric(pairs[0]).astype(float)
        diastolic = pd.to_numeric(pairs[1]).astype(float)
    else:
        systolic = pd.to_numeric(raw[task["numeric_columns"]["systolic_mmhg"]])
        diastolic = pd.to_numeric(
            raw[task["numeric_columns"]["diastolic_mmhg"]]
        )
    selected = (
        np.isfinite(systolic)
        & np.isfinite(diastolic)
        & systolic.gt(0)
        & diastolic.gt(0)
        & systolic.le(diastolic)
    )
    features = data.features.copy()
    features.loc[selected, "systolic_mmhg"] = systolic.loc[selected]
    features.loc[selected, "diastolic_mmhg"] = diastolic.loc[selected]
    return features
