"""Development-only glucose extension, separate from frozen final recipes.

Any is limited to estimator and artifact metadata boundaries.
"""

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from maternal_risk.data import ROOT
from maternal_risk.inference import Prediction, validate_measurements
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.provenance import text_sha256

COLUMNS = [
    "age",
    "temperature_f",
    "pulse_bpm",
    "systolic_mmhg",
    "diastolic_mmhg",
    "bmi",
    "glucose_source",
]
MODEL_PATH = "models/dashboard_glucose_v1/bangladesh.joblib"
METADATA_PATH = "results/dashboard_glucose/metadata.json"


def glucose_recipe() -> dict[str, Any]:
    """Return the separate seven-input development recipe."""
    return {
        "dataset": "bangladesh",
        "stratum": "glucose",
        "columns": list(COLUMNS),
        "classes": [0, 1, 2],
        "model": "random_forest",
        "method": "raw",
        "scope": "development_only",
    }


def train_glucose(root: Path = ROOT) -> None:
    """Fit the glucose extension on development records only.

    Args:
        root: Repository with verified prepared development artifacts.

    Raises:
        FileExistsError: If either output already exists.
        ValueError: If prepared artifact provenance fails verification.
    """
    model_path = root / MODEL_PATH
    metadata_path = root / METADATA_PATH
    if model_path.exists() or metadata_path.exists():
        raise FileExistsError(
            "Glucose artifacts already exist; not overwriting"
        )
    data = load_development("bangladesh", root)
    config = json.loads((root / "configs/baselines_v1.json").read_text())
    model = build_pipeline(
        "random_forest",
        config["models"]["random_forest"],
        COLUMNS,
        config["seed"],
        len(data.classes),
    )
    model.fit(data.features[COLUMNS], data.metadata["target"])
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    payload = buffer.getvalue()
    restored = joblib.load(io.BytesIO(payload))
    np.testing.assert_array_equal(
        model.predict_proba(data.features[COLUMNS].head(10)),
        restored.predict_proba(data.features[COLUMNS].head(10)),
    )
    inputs = [
        "configs/baselines_v1.json",
        "configs/protocol_v1.json",
        "results/protocol/v1_summary.json",
        "src/maternal_risk/glucose_extension.py",
        "src/maternal_risk/modeling.py",
    ]
    metadata = {
        "recipe": glucose_recipe(),
        "development_rows": len(data.features),
        "test_evaluated": False,
        "seed": config["seed"],
        "parameters": config["models"]["random_forest"],
        "model_sha256": hashlib.sha256(payload).hexdigest(),
        "inputs": {name: text_sha256(root / name) for name in inputs},
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(payload)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")


def predict_glucose(
    dataset: str,
    values: Mapping[str, float | None],
    root: Path = ROOT,
) -> Prediction:
    """Predict with the verified development-only glucose pipeline.

    Args:
        dataset: Bangladesh only; Tanzania uses its existing full recipe.
        values: Source-scale inputs; null or omitted fields are missing.
        root: Trusted repository containing the extension artifacts.

    Returns:
        Recorded-label probabilities and explicitly imputed fields.

    Raises:
        ValueError: For invalid inputs, provenance, schema, or probabilities.
        FileNotFoundError: If local extension artifacts are unavailable.
    """
    if dataset != "bangladesh":
        raise ValueError("The glucose extension is Bangladesh-only")
    row = validate_measurements(values, COLUMNS, dataset)
    metadata = json.loads((root / METADATA_PATH).read_text())
    if metadata["recipe"] != glucose_recipe():
        raise ValueError("Glucose recipe differs")
    for name, expected in metadata["inputs"].items():
        if text_sha256(root / name) != expected:
            raise ValueError("Glucose provenance differs")
    payload = (root / MODEL_PATH).read_bytes()
    if hashlib.sha256(payload).hexdigest() != metadata["model_sha256"]:
        raise ValueError("Glucose model checksum differs")
    model = joblib.load(io.BytesIO(payload))
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("Glucose model class order differs")
    probabilities = np.asarray(model.predict_proba(row), dtype=float)[0]
    if (
        probabilities.shape != (3,)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.isclose(probabilities.sum(), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError("Invalid glucose model probabilities")
    names = ["low", "mid", "high"]
    return Prediction(
        names[int(probabilities.argmax())],
        dict(zip(names, map(float, probabilities), strict=True)),
        tuple(str(key) for key in row if row[key].isna().iloc[0]),
    )
