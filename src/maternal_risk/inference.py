"""Validated inference using trusted, frozen research pipelines.

Any is restricted to serialized estimator and heterogeneous JSON boundaries.
"""

import hashlib
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.provenance import text_sha256


@dataclass(frozen=True)
class Prediction:
    """Dataset-specific output and explicitly imputed input fields."""

    label: str
    probabilities: dict[str, float]
    missing: tuple[str, ...]


def get_recipe(
    dataset: str,
    stratum: str,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Read a supported recipe after checking its final-run fingerprint.

    Args:
        dataset: Bangladesh or Tanzania dataset key.
        stratum: Full or reduced frozen measurement scenario.
        root: Repository containing the final plan and metadata.

    Returns:
        The matching frozen recipe with ordered columns and classes.

    Raises:
        ValueError: If the plan changed or the scenario is unsupported.
    """
    relative = "configs/final_evaluation_v1.json"
    metadata = json.loads(
        (root / "results/final/metadata.json").read_text(encoding="utf-8")
    )
    if text_sha256(root / relative) != metadata["inputs"][relative]:
        raise ValueError("Frozen recipe checksum differs")
    plan = json.loads((root / relative).read_text(encoding="utf-8"))
    for recipe in plan["recipes"]:
        if recipe["dataset"] == dataset and recipe["stratum"] == stratum:
            return dict(recipe)
    raise ValueError("Unsupported dataset or measurement scenario")


def validate_measurements(
    values: Mapping[str, float | None],
    columns: list[str],
    dataset: str,
) -> pd.DataFrame:
    """Validate source-scale measurements without learning preprocessing.

    Args:
        values: Measurements; omitted keys or None mean explicitly missing.
        columns: Frozen ordered input schema.
        dataset: Supported dataset name for study eligibility checks.

    Returns:
        One ordered row; missing values are NaN for saved imputation.

    Raises:
        ValueError: For unknown fields, invalid numbers, ineligible source
            ranges, inconsistent BP, or an entirely missing input.
    """
    if dataset not in {"bangladesh", "tanzania"}:
        raise ValueError("Unsupported dataset")
    if set(values) - set(columns):
        raise ValueError("Input includes unsupported measurements")
    cleaned = {}
    for column in columns:
        value = values.get(column)
        if value is None:
            cleaned[column] = np.nan
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{column}: enter a number or mark missing")
        elif not np.isfinite(value) or value <= 0:
            raise ValueError(f"{column}: enter a finite positive value")
        else:
            cleaned[column] = float(value)
    if all(np.isnan(value) for value in cleaned.values()):
        raise ValueError("Provide at least one observed measurement")
    if cleaned.get("age", np.nan) > 100:
        raise ValueError("Age exceeds the study's supported range")
    systolic = cleaned.get("systolic_mmhg", np.nan)
    diastolic = cleaned.get("diastolic_mmhg", np.nan)
    if systolic <= diastolic:
        raise ValueError("Systolic BP must exceed diastolic BP")
    if dataset == "bangladesh":
        temperature = cleaned.get("temperature_f", np.nan)
        if not np.isnan(temperature) and not 95 <= temperature <= 105:
            raise ValueError("Temperature is outside study eligibility")
        if diastolic < 50:
            raise ValueError("Diastolic BP is outside study eligibility")
    return pd.DataFrame([cleaned], columns=columns)


def predict_measurements(
    dataset: str,
    stratum: str,
    values: Mapping[str, float | None],
    root: Path = ROOT,
) -> Prediction:
    """Predict with a verified local model without storing inputs.

    Args:
        dataset: Dataset-specific task; labels are never pooled.
        stratum: Full or reduced scenario.
        values: Source-scale measurements with explicit missingness.
        root: Trusted repository containing local frozen artifacts.

    Returns:
        Argmax label, ordered class probabilities, and missing fields.

    Raises:
        ValueError: For invalid inputs, altered artifacts, or invalid output.
        FileNotFoundError: If the model has not been reproduced locally.
    """
    recipe = get_recipe(dataset, stratum, root)
    row = validate_measurements(values, recipe["columns"], dataset)
    relative = f"models/final_v1/{dataset}_{stratum}.joblib"
    metadata = json.loads(
        (root / "results/final/metadata.json").read_text(encoding="utf-8")
    )
    payload = (root / relative).read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["outputs"][relative]:
        raise ValueError("Model checksum differs; refusing to load")
    model = joblib.load(io.BytesIO(payload))
    if list(model.classes_) != recipe["classes"]:
        raise ValueError("Model class order differs from recipe")
    probabilities = np.asarray(model.predict_proba(row), dtype=float)[0]
    if (
        probabilities.shape != (len(recipe["classes"]),)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Model produced invalid probabilities")
    names = (
        ["low", "high"] if dataset == "tanzania" else ["low", "mid", "high"]
    )
    return Prediction(
        names[int(probabilities.argmax())],
        dict(zip(names, map(float, probabilities), strict=True)),
        tuple(str(column) for column in row if row[column].isna().iloc[0]),
    )
