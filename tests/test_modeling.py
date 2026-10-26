"""Synthetic regression tests for model isolation and risk metrics."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from maternal_risk.evaluation import classification_metrics
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.provenance import text_sha256


class ModelingTests(unittest.TestCase):
    """Verify training-only statistics and correct risk-error accounting."""

    def test_imputation_is_training_only_and_retains_empty_feature(
        self,
    ) -> None:
        """Validation extremes cannot alter medians or empty-column shape."""
        x = pd.DataFrame(
            {
                "age": [10.0, 20.0, np.nan, 30.0],
                "empty": [np.nan] * 4,
                "identifier": [1, 2, 3, 4],
            }
        )
        pipeline = build_pipeline(
            "logistic_regression",
            {"max_iter": 2000},
            ["age", "empty"],
            42,
            2,
        )
        pipeline.fit(x, [0, 1, 0, 1])
        imputer = pipeline.named_steps["impute"]
        np.testing.assert_allclose(imputer.statistics_, [20, 0])
        before = imputer.statistics_.copy()
        validation = pd.DataFrame(
            {
                "age": [9999.0, np.nan],
                "empty": [7.0, np.nan],
                "identifier": [99999, -99999],
            }
        )
        probabilities = pipeline.predict_proba(validation)
        np.testing.assert_array_equal(before, imputer.statistics_)
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        validation["identifier"] = 0
        np.testing.assert_allclose(
            probabilities, pipeline.predict_proba(validation)
        )

    def test_all_estimators_produce_aligned_three_class_probabilities(
        self,
    ) -> None:
        """Exercise all model factories with a small synthetic task."""
        x = pd.DataFrame({"a": np.arange(30, dtype=float)})
        y = np.arange(30) % 3
        models: dict[str, dict[str, Any]] = {
            "dummy": {"strategy": "most_frequent"},
            "logistic_regression": {"max_iter": 2000},
            "decision_tree": {"max_depth": 2},
            "random_forest": {"n_estimators": 2, "n_jobs": 1},
            "xgboost": {"n_estimators": 2, "max_depth": 2, "n_jobs": 1},
        }
        for name, parameters in models.items():
            with self.subTest(model=name):
                pipeline = build_pipeline(name, parameters, ["a"], 42, 3)
                pipeline.fit(x, y)
                self.assertEqual(list(pipeline.classes_), [0, 1, 2])
                self.assertEqual(pipeline.predict_proba(x).shape, (30, 3))
                self.assertEqual(
                    "scale" in pipeline.named_steps,
                    name == "logistic_regression",
                )

    def test_under_triage_uses_true_high_denominator(self) -> None:
        """Separate high-to-mid from high-to-low errors in three classes."""
        truth = np.array([2, 2, 2, 0], dtype=np.int64)
        prediction = np.array([0, 1, 2, 0], dtype=np.int64)
        probabilities = np.eye(3)[prediction].astype(np.float64)
        result = classification_metrics(
            truth, prediction, probabilities, [0, 1, 2]
        )
        self.assertEqual(result["n_high"], 3)
        self.assertAlmostEqual(result["high_risk_recall"], 1 / 3)
        self.assertAlmostEqual(result["severe_under_triage"], 1 / 3)
        self.assertAlmostEqual(result["high_to_mid"], 1 / 3)
        self.assertEqual(result["confusion_matrix"][-1], [1, 1, 1])

    def test_no_high_class_is_undefined(self) -> None:
        """No high-risk support must not imply zero risk or perfect recall."""
        truth = np.array([0, 0], dtype=np.int64)
        result = classification_metrics(
            truth, truth, np.array([[0.9, 0.1], [0.8, 0.2]]), [0, 1]
        )
        self.assertIsNone(result["high_risk_recall"])
        self.assertIsNone(result["severe_under_triage"])
        self.assertIsNone(result["high_to_mid"])

    def test_text_hashes_are_portable_across_line_endings(self) -> None:
        """Git text normalization must not invalidate source provenance."""
        with tempfile.TemporaryDirectory() as folder:
            unix = Path(folder) / "unix.py"
            windows = Path(folder) / "windows.py"
            unix.write_bytes(b"a\nb\n")
            windows.write_bytes(b"a\r\nb\r\n")
            self.assertEqual(text_sha256(unix), text_sha256(windows))

    def test_invalid_probabilities_fail(self) -> None:
        """Reject probabilities with a mismatched class dimension."""
        labels = np.array([0, 1], dtype=np.int64)
        with self.assertRaises(ValueError):
            classification_metrics(labels, labels, np.ones((2, 3)), [0, 1])

    def test_probability_drift_is_normalized_but_invalid_sums_fail(
        self,
    ) -> None:
        """Normalize float32 drift and reject malformed probabilities."""
        truth = np.array([0, 1], dtype=np.int64)
        probabilities = np.array([[0.9, 0.1], [0.2, 0.8]]) * (1 + 1e-8)
        result = classification_metrics(truth, truth, probabilities, [0, 1])
        self.assertAlmostEqual(result["log_loss"], -np.log([0.9, 0.8]).mean())
        with self.assertRaises(ValueError):
            classification_metrics(truth, truth, probabilities * 1.1, [0, 1])

    def test_loader_excludes_test_rows_and_rejects_corruption(self) -> None:
        """Verify test exclusion and hash checking at the training boundary."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {
                "development_folds": 2,
                "datasets": {
                    "example": {
                        "labels": {"low": 0, "high": 1},
                        "tiers": {"full": ["age"]},
                    }
                },
            }
            content = json.dumps(config).encode()
            path = root / "configs/protocol_v1.json"
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
            tables = {
                "data/processed/v1/example_features.csv": pd.DataFrame(
                    {"age": [20, 30, 999999]}
                ),
                "data/splits/v1/example.csv": pd.DataFrame(
                    {
                        "record_id": ["a", "b", "test-only"],
                        "duplicate_group": ["1", "2", "3"],
                        "target": [0, 1, 1],
                        "cv_fold": [0, 1, -1],
                        "partition": ["development", "development", "test"],
                    }
                ),
            }
            hashes = {}
            for relative, table in tables.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                table.to_csv(path, index=False)
                hashes[relative] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
            report = {
                "config_sha256": hashlib.sha256(content).hexdigest(),
                "datasets": {"example": {"artifact_sha256": hashes}},
            }
            path = root / "results/protocol/v1_summary.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(report))
            data = load_development("example", root)
            self.assertEqual(data.features.age.tolist(), [20, 30])
            self.assertNotIn("test-only", data.metadata.record_id.tolist())
            (root / "data/processed/v1/example_features.csv").write_text("bad")
            with self.assertRaises(ValueError):
                load_development("example", root)
