"""Verified development-only loading and fold-fitted model pipelines."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from maternal_risk.data import ROOT
from maternal_risk.provenance import text_sha256


@dataclass
class DevelopmentData:
    """Verified development features and aligned metadata; no test records."""

    features: pd.DataFrame
    metadata: pd.DataFrame
    classes: list[int]
    tier: str


def load_development(dataset: str, root: Path = ROOT) -> DevelopmentData:
    """Verify frozen artifacts and discard held-out rows before modeling.

    Args:
        dataset: Dataset name in the frozen protocol configuration.
        root: Repository root with prepared artifacts.

    Returns:
        Development-only features and metadata in shared row order.

    Raises:
        ValueError: If provenance, alignment, or group isolation is invalid.
    """
    config_bytes = (root / "configs/protocol_v1.json").read_bytes()
    protocol = json.loads(config_bytes)
    report = json.loads(
        (root / "results/protocol/v1_summary.json").read_text()
    )
    if (
        text_sha256(root / "configs/protocol_v1.json")
        != report["config_sha256"]
    ):
        raise ValueError("Protocol configuration changed after freezing")
    for relative, expected in report["datasets"][dataset][
        "artifact_sha256"
    ].items():
        if (
            hashlib.sha256((root / relative).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"Prepared artifact checksum differs: {relative}")
    task = protocol["datasets"][dataset]
    tier = list(task["tiers"])[-1]
    columns = task["tiers"][tier]
    features = pd.read_csv(root / f"data/processed/v1/{dataset}_features.csv")
    metadata = pd.read_csv(
        root / f"data/splits/v1/{dataset}.csv",
        dtype={"record_id": str, "duplicate_group": str},
    )
    if len(features) != len(metadata) or list(features.columns) != columns:
        raise ValueError("Feature schema or row alignment differs")
    if not metadata["record_id"].is_unique:
        raise ValueError("Record IDs are not unique")
    if set(metadata["partition"]) != {"development", "test"}:
        raise ValueError("Invalid partition labels")
    for column in ["partition", "cv_fold"]:
        if metadata.groupby("duplicate_group")[column].nunique().max() != 1:
            raise ValueError("Duplicate groups cross validation boundaries")
    selected = metadata["partition"].eq("development")
    metadata = metadata.loc[selected].reset_index(drop=True)
    features = features.loc[selected, columns].reset_index(drop=True)
    if set(metadata["cv_fold"]) != set(range(protocol["development_folds"])):
        raise ValueError("Development CV folds do not match protocol")
    classes = sorted(task["labels"].values())
    if not metadata["target"].isin(classes).all():
        raise ValueError("Unknown development target")
    return DevelopmentData(features, metadata, classes, tier)


def build_pipeline(
    model: str,
    parameters: dict[str, Any],
    columns: list[str],
    seed: int,
    class_count: int,
) -> Pipeline:
    """Build an unfitted measurement selector, imputer, and classifier.

    Args:
        model: One of the five configured baseline estimator names.
        parameters: Estimator keyword arguments from the versioned config.
        columns: Only permitted measurements, in their fixed order.
        seed: Random seed for reproducible stochastic estimators.
        class_count: Number of target classes, used for XGBoost's objective.

    Returns:
        Unfitted pipeline. Median/indicator/scaler statistics are learned
        only when fit is called on a training fold. Empty training columns
        are retained and filled with zero. Other input fields are dropped.

    Raises:
        ValueError: If the model key is unknown.
    """
    estimator: Any
    if model == "dummy":
        estimator = DummyClassifier(**parameters)
    elif model == "logistic_regression":
        estimator = LogisticRegression(random_state=seed, **parameters)
    elif model == "decision_tree":
        estimator = DecisionTreeClassifier(random_state=seed, **parameters)
    elif model == "random_forest":
        estimator = RandomForestClassifier(random_state=seed, **parameters)
    elif model == "xgboost":
        objective = "binary:logistic" if class_count == 2 else "multi:softprob"
        estimator = XGBClassifier(
            objective=objective, random_state=seed, **parameters
        )
    else:
        raise ValueError(f"Unknown baseline: {model}")
    selector = ColumnTransformer(
        [("measurements", "passthrough", columns)], remainder="drop"
    )
    steps = [
        ("select", selector),
        (
            "impute",
            SimpleImputer(
                strategy="median", add_indicator=True, keep_empty_features=True
            ),
        ),
    ]
    if model == "logistic_regression":
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)
