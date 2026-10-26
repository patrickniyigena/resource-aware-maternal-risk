"""Protect calibration boundaries, probabilities, and selection."""

import unittest

import numpy as np
import pandas as pd

from maternal_risk.calibration import (
    build_calibrator,
    calibration_splits,
    probability_diagnostics,
    rank_candidates,
    reliability_table,
)
from maternal_risk.modeling import build_pipeline
from maternal_risk.review_training import _subgroup_rows


class CalibrationTests(unittest.TestCase):
    """Check nested groups, metric definitions, and selection eligibility."""

    def test_inner_groups_are_isolated_and_rows_covered_once(self) -> None:
        """Keep duplicate copies together with complete inner class support."""
        labels = np.tile([0, 0, 1, 1, 2, 2], 12).astype(np.int64)
        groups = np.repeat(np.arange(36), 2).astype(str)
        splits = calibration_splits(labels, groups, 3, 42)
        seen = np.zeros(len(labels), dtype=int)
        for train, valid in splits:
            self.assertFalse(set(groups[train]) & set(groups[valid]))
            self.assertEqual(set(labels[train]), {0, 1, 2})
            self.assertEqual(set(labels[valid]), {0, 1, 2})
            seen[valid] += 1
        np.testing.assert_array_equal(seen, np.ones(len(labels)))
        with self.assertRaises(ValueError):
            calibration_splits(
                np.zeros(10, dtype=np.int64), np.arange(10).astype(str), 3, 42
            )

    def test_calibrator_fits_preprocessing_on_training_only(self) -> None:
        """Validation extremes do not alter the fitted full-training median."""
        x = pd.DataFrame({"age": np.tile([20.0, 30.0, np.nan, 40.0], 15)})
        labels = np.tile([0, 1, 0, 1], 15).astype(np.int64)
        groups = np.arange(len(x)).astype(str)
        splits = calibration_splits(labels, groups, 3, 42)
        pipeline = build_pipeline(
            "logistic_regression", {"max_iter": 1000}, ["age"], 42, 2
        )
        calibrated = build_calibrator(pipeline, splits).fit(x, labels)
        fitted = calibrated.calibrated_classifiers_[0].estimator
        before = fitted.named_steps["impute"].statistics_.copy()
        p = calibrated.predict_proba(pd.DataFrame({"age": [1e8, np.nan]}))
        np.testing.assert_array_equal(before, [30.0])
        np.testing.assert_array_equal(
            fitted.named_steps["impute"].statistics_, before
        )
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_brier_definitions_and_invalid_inputs(self) -> None:
        """Check both Brier score definitions."""
        scores = probability_diagnostics(
            np.array([0, 1]), np.array([[0.75, 0.25], [0.25, 0.75]]), [0, 1]
        )
        self.assertAlmostEqual(scores["brier_multiclass"], 0.125)
        self.assertAlmostEqual(scores["brier_high"], 0.0625)
        with self.assertRaises(ValueError):
            probability_diagnostics(
                np.array([0]), np.array([[0.8, 0.8]]), [0, 1]
            )

    def test_reliability_retains_empty_bins_and_endpoints(self) -> None:
        """Include p=1 in the final bin and retain undefined means."""
        table = reliability_table(
            np.array([False, True]), np.array([0.0, 1.0]), 10
        )
        self.assertEqual(table["n"].sum(), 2)
        self.assertEqual(table.iloc[0]["n"], 1)
        self.assertEqual(table.iloc[-1]["n"], 1)
        self.assertTrue(table.iloc[1:9]["mean_probability"].isna().all())

    def test_selection_eligibility_then_recall_and_name(self) -> None:
        """Apply eligibility before recall ranking."""
        frame = pd.DataFrame(
            {
                "candidate": ["all_high", "b", "a"],
                "macro_f1_mean": [0.4, 0.6, 0.6],
                "high_risk_recall_mean": [1.0, 0.8, 0.8],
                "severe_under_triage_mean": [0.0, 0.2, 0.2],
                "pipeline_bytes_mean": [1, 20, 20],
            }
        )
        ranked = rank_candidates(frame, 0.4, 0.01)
        self.assertEqual(ranked["candidate"].tolist(), ["a", "b"])
        self.assertTrue(rank_candidates(frame, 0.7, 0.01).empty)

    def test_small_subgroups_suppress_rates_but_keep_counts(self) -> None:
        """Tiny strata retain denominators without unstable reported rates."""
        rows = _subgroup_rows(
            pd.DataFrame({"age": [18.0, 40.0]}),
            np.array([0, 1]),
            np.array([0, 0]),
            np.array([[0.9, 0.1], [0.6, 0.4]]),
            [0, 1],
            {"minimum_subgroup_n": 30, "minimum_high_n": 10},
        )
        older = next(row for row in rows if row["subgroup"] == "age_35_plus")
        self.assertEqual(older["n_high"], 1)
        self.assertEqual(older["high_to_low_count"], 1)
        self.assertIsNone(older["high_risk_recall"])


if __name__ == "__main__":
    unittest.main()
