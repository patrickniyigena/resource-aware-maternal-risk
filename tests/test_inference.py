"""Synthetic validation and trusted-artifact inference checks."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.inference import (
    get_recipe,
    predict_measurements,
    validate_measurements,
)
from maternal_risk.modeling import build_pipeline
from maternal_risk.provenance import text_sha256


class InferenceTests(unittest.TestCase):
    """Protect missingness, schema isolation, and saved-pipeline parity."""

    def test_missing_is_not_zero(self) -> None:
        """Pass explicit missingness to imputation while rejecting zero."""
        row = validate_measurements(
            {"age": 25.0}, ["age", "pulse_bpm"], "tanzania"
        )
        self.assertTrue(row["pulse_bpm"].isna().iloc[0])
        for invalid in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                validate_measurements({"age": invalid}, ["age"], "tanzania")
        with self.assertRaises(ValueError):
            validate_measurements({"age": None}, ["age"], "tanzania")

    def test_schema_and_study_ranges(self) -> None:
        """Reject unsupported fields, BP ordering, and source exclusions."""
        for values, columns in (
            ({"age": 25.0, "extra": 1.0}, ["age"]),
            ({"age": 101.0}, ["age"]),
            (
                {"systolic_mmhg": 80.0, "diastolic_mmhg": 90.0},
                ["systolic_mmhg", "diastolic_mmhg"],
            ),
            ({"temperature_f": 37.0}, ["temperature_f"]),
        ):
            with self.assertRaises(ValueError):
                validate_measurements(values, columns, "bangladesh")

    def test_pipeline_parity_and_corruption_guard(self) -> None:
        """Verify predictions and reject corrupted models before loading."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in ("configs", "results/final", "models/final_v1"):
                (root / directory).mkdir(parents=True)
            recipe = {
                "dataset": "tanzania",
                "stratum": "reduced",
                "columns": ["age"],
                "classes": [0, 1],
            }
            plan = root / "configs/final_evaluation_v1.json"
            plan.write_text(json.dumps({"recipes": [recipe]}))
            model = build_pipeline("logistic_regression", {}, ["age"], 42, 2)
            model.fit(
                pd.DataFrame({"age": [20.0, 30.0, 40.0, 50.0]}), [0, 0, 1, 1]
            )
            relative = "models/final_v1/tanzania_reduced.joblib"
            path = root / relative
            joblib.dump(model, path)
            (root / "results/final/metadata.json").write_text(
                json.dumps(
                    {
                        "inputs": {
                            "configs/final_evaluation_v1.json": text_sha256(
                                plan
                            )
                        },
                        "outputs": {
                            relative: hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest()
                        },
                    }
                )
            )
            result = predict_measurements(
                "tanzania", "reduced", {"age": 28.0}, root
            )
            expected = model.predict_proba(pd.DataFrame({"age": [28.0]}))[0]
            np.testing.assert_allclose(
                list(result.probabilities.values()), expected
            )
            with self.assertRaises(ValueError):
                get_recipe("bangladesh", "reduced", root)
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict_measurements(
                    "tanzania", "reduced", {"age": 28.0}, root
                )

    @unittest.skipUnless(
        all(
            (ROOT / f"models/final_v1/{dataset}_{tier}.joblib").exists()
            for dataset in ("tanzania", "bangladesh")
            for tier in ("full", "reduced")
        ),
        "Local frozen models are optional in CI",
    )
    def test_local_frozen_models_match_direct_predictions(self) -> None:
        """Check all four actual models using only invented inputs."""
        for dataset in ("tanzania", "bangladesh"):
            for tier in ("full", "reduced"):
                recipe = get_recipe(dataset, tier)
                values: dict[str, float | None] = dict.fromkeys(
                    recipe["columns"], None
                )
                values["age"] = 28.0
                result = predict_measurements(dataset, tier, values)
                model = joblib.load(
                    ROOT / f"models/final_v1/{dataset}_{tier}.joblib"
                )
                row = validate_measurements(values, recipe["columns"], dataset)
                np.testing.assert_allclose(
                    list(result.probabilities.values()),
                    model.predict_proba(row)[0],
                    rtol=0,
                    atol=0,
                )
