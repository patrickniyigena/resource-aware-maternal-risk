"""Verify exact grouped Shapley games and paired permutation behavior."""

import unittest

import numpy as np
import pandas as pd

from maternal_risk.explanations import exact_group_shapley, grouped_permutation


def additive_probability(frame: pd.DataFrame) -> np.ndarray:
    """Provide a known additive probability function for analytic tests."""
    high = 0.1 + 0.2 * frame["a"].to_numpy() + 0.3 * frame["b"].to_numpy()
    return np.column_stack([1 - high, high])


class ExplanationTests(unittest.TestCase):
    """Protect additivity, symmetry, dummy players, and BP pairing."""

    def test_additive_game_matches_closed_form(self) -> None:
        """Recover exact effects relative to empirical background means."""
        background = pd.DataFrame({"a": [0.0, 1.0], "b": [0.0, 0.0]})
        sample = pd.DataFrame({"a": [1.0], "b": [1.0]})
        result = exact_group_shapley(
            additive_probability, sample, background, {"a": ["a"], "b": ["b"]}
        )
        np.testing.assert_allclose(
            result.values.to_numpy(), [[0.1, 0.3]], atol=1e-12
        )
        self.assertAlmostEqual(result.base_value, 0.2)
        self.assertLess(result.max_additivity_error, 1e-12)

    def test_interaction_game_is_symmetric(self) -> None:
        """Split a two-player interaction equally without approximation."""

        def predict(frame: pd.DataFrame) -> np.ndarray:
            """Return a symmetric interaction probability."""
            high = (frame["a"] * frame["b"]).to_numpy()
            return np.column_stack([1 - high, high])

        result = exact_group_shapley(
            predict,
            pd.DataFrame({"a": [1.0], "b": [1.0]}),
            pd.DataFrame({"a": [0.0], "b": [0.0]}),
            {"a": ["a"], "b": ["b"]},
        )
        np.testing.assert_allclose(result.values.to_numpy(), [[0.5, 0.5]])

    def test_constant_model_has_zero_attribution(self) -> None:
        """Give constant probabilities zero feature importance."""

        def predict(frame: pd.DataFrame) -> np.ndarray:
            """Return the same probabilities for all rows."""
            return np.tile([0.4, 0.6], (len(frame), 1))

        result = exact_group_shapley(
            predict,
            pd.DataFrame({"a": [5.0]}),
            pd.DataFrame({"a": [0.0, 1.0]}),
            {"a": ["a"]},
        )
        np.testing.assert_allclose(result.values, 0)

    def test_bp_group_stays_paired_in_both_explainers(self) -> None:
        """Keep paired readings together in a measurement group."""

        def predict(frame: pd.DataFrame) -> np.ndarray:
            """Check pressure pairs and return synthetic probabilities."""
            np.testing.assert_allclose(frame["s"] - frame["d"], 40)
            high = np.where(frame["s"].to_numpy() > 120, 0.8, 0.2)
            return np.column_stack([1 - high, high])

        x = pd.DataFrame(
            {"s": [110.0, 120.0, 130.0, 140.0], "d": [70.0, 80.0, 90.0, 100.0]}
        )
        original = x.copy()
        groups = {"bp": ["s", "d"]}
        result = exact_group_shapley(predict, x.iloc[[3]], x.iloc[:2], groups)
        np.testing.assert_allclose(result.values, [[0.6]])
        first = grouped_permutation(
            predict, x, np.array([0, 0, 1, 1]), [0, 1], groups, 5, 42
        )
        second = grouped_permutation(
            predict, x, np.array([0, 0, 1, 1]), [0, 1], groups, 5, 42
        )
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(x, original)

    def test_invalid_group_schema_is_rejected(self) -> None:
        """Reject overlapping players rather than double-counting a feature."""
        x = pd.DataFrame({"a": [0.0], "b": [0.0]})
        with self.assertRaises(ValueError):
            exact_group_shapley(
                additive_probability, x, x, {"a": ["a", "b"], "b": ["b"]}
            )


if __name__ == "__main__":
    unittest.main()
