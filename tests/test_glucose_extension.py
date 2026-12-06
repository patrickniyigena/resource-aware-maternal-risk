"""Protect the separate glucose model and its inference boundary."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from maternal_risk.data import ROOT
from maternal_risk.glucose_extension import (
    COLUMNS,
    METADATA_PATH,
    MODEL_PATH,
    predict_glucose,
    train_glucose,
)
from maternal_risk.modeling import DevelopmentData
from maternal_risk.web_api import app


class GlucoseTests(unittest.TestCase):
    """Use synthetic training rows, never patient data."""

    def test_training_inference_and_integrity(self) -> None:
        """Use glucose, preserve missingness, and reject altered models."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (
                "configs/baselines_v1.json",
                "configs/protocol_v1.json",
                "results/protocol/v1_summary.json",
                "src/maternal_risk/glucose_extension.py",
                "src/maternal_risk/modeling.py",
            ):
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            frame = pd.DataFrame(1.0, index=range(90), columns=COLUMNS)
            frame["glucose_source"] = np.repeat([4.0, 6.0, 8.0], 30)
            metadata = pd.DataFrame({"target": np.repeat([0, 1, 2], 30)})
            development = DevelopmentData(frame, metadata, [0, 1, 2], "T4")
            with patch(
                "maternal_risk.glucose_extension.load_development",
                return_value=development,
            ) as loader:
                train_glucose(root)
                loader.assert_called_once_with("bangladesh", root)
            low = predict_glucose("bangladesh", {"glucose_source": 4}, root)
            high = predict_glucose("bangladesh", {"glucose_source": 8}, root)
            self.assertEqual(low.label, "low")
            self.assertEqual(high.label, "high")
            self.assertIn("age", low.missing)
            self.assertAlmostEqual(sum(high.probabilities.values()), 1)
            saved = json.loads((root / METADATA_PATH).read_text())
            self.assertFalse(saved["test_evaluated"])
            with self.assertRaises(FileExistsError):
                train_glucose(root)
            with self.assertRaises(ValueError):
                predict_glucose("tanzania", {"age": 28}, root)
            with self.assertRaises(ValueError):
                predict_glucose("bangladesh", {"hba1c_source": 40}, root)
            (root / MODEL_PATH).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                predict_glucose("bangladesh", {"age": 28}, root)

    def test_api_schema_and_dataset_isolation(self) -> None:
        """Offer seven Bangladesh inputs and reject invalid requests."""
        client = TestClient(app)
        context = client.get("/api/context").json()
        self.assertEqual(len(context["tanzania"]["glucose"]["fields"]), 4)
        fields = context["bangladesh"]["glucose"]["fields"]
        self.assertEqual([item["key"] for item in fields], COLUMNS)
        for dataset, values in (
            ("tanzania", {"bmi": 23}),
            ("bangladesh", {"glucose_source": -1}),
            ("bangladesh", {"hba1c_source": 40}),
        ):
            response = client.post(
                "/api/predict",
                json={
                    "dataset": dataset,
                    "stratum": "glucose",
                    "values": values,
                },
            )
            self.assertEqual(response.status_code, 422)
