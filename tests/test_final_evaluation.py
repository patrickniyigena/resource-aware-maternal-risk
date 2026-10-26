"""Protect paired sampling, undefined rates, and one-time evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from maternal_risk.final_evaluation import (
    group_resamples,
    paired_intervals,
    run_final_evaluation,
    verify_final_outputs,
)
from maternal_risk.modeling import DevelopmentData


class FinalEvaluationTests(unittest.TestCase):
    """Use synthetic rows without accessing the real held-out partitions."""

    def test_whole_groups_and_reproducibility(self) -> None:
        """Preserve every row and repeated occurrence within sampled groups."""
        groups = np.array(["a", "a", "b", "c", "c", "c"])
        first = group_resamples(groups, 20, 42)
        second = group_resamples(groups, 20, 42)
        for left, right in zip(first, second, strict=True):
            np.testing.assert_array_equal(left, right)
            counts = np.bincount(left, minlength=6)
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[3], counts[4])
            self.assertEqual(counts[4], counts[5])
            self.assertEqual(counts[0] + counts[2] + counts[3], 3)
        with self.assertRaises(ValueError):
            group_resamples(np.array([], dtype=str), 20, 42)

    def test_identical_models_have_zero_paired_difference(self) -> None:
        """Pair identical predictions and count undefined binary rates."""
        truth = np.array([0, 0, 1, 1])
        p = np.array([[0.9, 0.1], [0.6, 0.4], [0.1, 0.9], [0.6, 0.4]])
        draws, bounds = paired_intervals(
            truth,
            np.array(["a", "a", "b", "b"]),
            {"full": p, "reduced": p},
            [0, 1],
            40,
            42,
        )
        delta = draws.loc[draws["comparison"].eq("delta"), "value"].dropna()
        np.testing.assert_array_equal(delta, np.zeros(len(delta)))
        binary = bounds.loc[bounds["metric"].eq("high_to_mid")]
        self.assertTrue(binary["valid_replicates"].eq(0).all())
        recall = bounds.loc[bounds["metric"].eq("high_risk_recall")]
        self.assertTrue(recall["valid_replicates"].lt(40).all())

    def test_delta_direction(self) -> None:
        """Report reduced minus full, so a recall loss is negative."""
        truth = np.array([0, 1])
        _, bounds = paired_intervals(
            truth,
            np.array(["a", "b"]),
            {
                "full": np.array([[0.9, 0.1], [0.1, 0.9]]),
                "reduced": np.array([[0.9, 0.1], [0.9, 0.1]]),
            },
            [0, 1],
            10,
            42,
        )
        row = bounds.loc[
            bounds["comparison"].eq("delta")
            & bounds["metric"].eq("high_risk_recall")
        ].iloc[0]
        self.assertEqual(row["estimate"], -1)

    def test_completed_run_does_not_fit_or_predict(self) -> None:
        """A completed run only verifies the saved artifacts."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "results/final"
            output.mkdir(parents=True)
            (output / "metadata.json").write_text("{}")
            with patch(
                "maternal_risk.final_evaluation.verify_final_outputs",
                return_value={"status": "complete"},
            ) as verify:
                self.assertEqual(
                    run_final_evaluation(root)["status"], "complete"
                )
                verify.assert_called_once_with(root)

    def test_corrupted_artifact_is_rejected(self) -> None:
        """Fail verification on changed output bytes."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "results/final"
            output.mkdir(parents=True)
            (root / "example.txt").write_text("changed")
            (output / "metadata.json").write_text(
                json.dumps(
                    {
                        "inputs": {},
                        "outputs": {"example.txt": "incorrect"},
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "output changed"):
                verify_final_outputs(root)

    def test_end_to_end_uses_only_development_for_fit(self) -> None:
        """Exercise serialization, held-out metrics, and interruption guard."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for directory in (
                "configs",
                "docs",
                "src/maternal_risk",
                "data/processed/v1",
                "data/splits/v1",
            ):
                (root / directory).mkdir(parents=True)
            for filename in (
                "final_evaluation.py",
                "modeling.py",
                "calibration.py",
                "evaluation.py",
            ):
                (root / "src/maternal_risk" / filename).write_text("synthetic")
            (root / "docs/FINAL_METHODS.md").write_text("synthetic")
            recipe = {
                "dataset": "synthetic",
                "columns": ["age"],
                "classes": [0, 1],
                "model": "dummy",
                "method": "raw",
                "parameters": {"strategy": "most_frequent"},
                "refit_seed": 42,
            }
            (root / "configs/final_evaluation_v1.json").write_text(
                json.dumps(
                    {
                        "provenance": {},
                        "paired_bootstrap_groups": 10,
                        "bootstrap_seed": 42,
                        "recipes": [
                            {**recipe, "stratum": key}
                            for key in ("full", "reduced")
                        ],
                    }
                )
            )
            features = pd.DataFrame(
                {"age": [20.0, 30.0, 40.0, 50.0, 1e6, 2e6]}
            )
            metadata = pd.DataFrame(
                {
                    "record_id": list("abcdef"),
                    "duplicate_group": list("abcdef"),
                    "target": [0, 1, 0, 1, 0, 1],
                    "partition": ["development"] * 4 + ["test"] * 2,
                }
            )
            features.to_csv(
                root / "data/processed/v1/synthetic_features.csv", index=False
            )
            metadata.to_csv(root / "data/splits/v1/synthetic.csv", index=False)
            development = DevelopmentData(
                features.iloc[:4], metadata.iloc[:4], [0, 1], "T0"
            )
            with (
                patch("maternal_risk.final_evaluation.verify_review_outputs"),
                patch(
                    "maternal_risk.final_evaluation.load_development",
                    return_value=development,
                ),
            ):
                result = run_final_evaluation(root)
                self.assertTrue(result["test_evaluated"])
                model = joblib.load(
                    root / "models/final_v1/synthetic_full.joblib"
                )
                np.testing.assert_array_equal(
                    model.named_steps["impute"].statistics_, [35.0]
                )
                self.assertEqual(run_final_evaluation(root), result)
                (root / "results/final/metadata.json").unlink()
                with self.assertRaises(FileExistsError):
                    run_final_evaluation(root)
