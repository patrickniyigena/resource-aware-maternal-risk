"""Protect measurement masking, structural removal, and paired CV semantics."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from maternal_risk.modeling import DevelopmentData
from maternal_risk.resource_training import _evaluate_scenario
from maternal_risk.resources import (
    Scenario,
    mask_measurements,
    restore_source_pressures,
    select_shortlist,
    structural_scenarios,
)


class ResourceTests(unittest.TestCase):
    """Verify availability experiments without downloading source records."""

    def test_masks_preserve_inputs_and_pair_pressures(self) -> None:
        """Masks are nested and paired while preserving original NaNs."""
        x = pd.DataFrame({"s": [120.0] * 100, "d": [80.0] * 100})
        x.loc[0, "s"] = np.nan
        before = x.copy()
        groups = {"blood_pressure": ["s", "d"]}
        low = mask_measurements(x, groups, 0.25, 11)
        high = mask_measurements(x, groups, 0.75, 11)
        pd.testing.assert_frame_equal(x, before)
        pd.testing.assert_frame_equal(
            low, mask_measurements(x, groups, 0.25, 11)
        )
        self.assertTrue((low.isna() <= high.isna()).all().all())
        self.assertTrue(low.loc[0].isna()["s"])
        self.assertTrue(
            low.loc[1:, "s"].isna().equals(low.loc[1:, "d"].isna())
        )
        pd.testing.assert_frame_equal(x, mask_measurements(x, groups, 0, 11))
        self.assertTrue(mask_measurements(x, groups, 1, 11).isna().all().all())
        self.assertFalse(low.equals(mask_measurements(x, groups, 0.25, 22)))

    def test_invalid_masks_fail(self) -> None:
        """Invalid rates and incomplete or overlapping schemas fail early."""
        x = pd.DataFrame({"a": [1.0], "b": [2.0]})
        for rate in [-0.1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                mask_measurements(x, {"a": ["a"], "b": ["b"]}, rate, 11)
        for groups in [{"a": ["a"]}, {"a": ["a", "b"], "b": ["b"]}]:
            with self.assertRaises(ValueError):
                mask_measurements(x, groups, 0.5, 11)

    def test_group_order_does_not_change_masks(self) -> None:
        """Group-specific random streams survive dictionary reordering."""
        x = pd.DataFrame({"a": np.ones(30), "b": np.ones(30)})
        pd.testing.assert_frame_equal(
            mask_measurements(x, {"a": ["a"], "b": ["b"]}, 0.5, 11),
            mask_measurements(x, {"b": ["b"], "a": ["a"]}, 0.5, 11),
        )

    def test_structural_and_laboratory_schemas(self) -> None:
        """Remove paired BP columns and isolate laboratory additions."""
        tiers = {"T0": ["age"], "T1": ["age", "s", "d", "g", "h"]}
        groups = {
            "age": ["age"],
            "blood_pressure": ["s", "d"],
            "glucose": ["g"],
            "hba1c": ["h"],
        }
        scenarios = {s.name: s for s in structural_scenarios(tiers, groups)}
        self.assertEqual(
            scenarios["without_blood_pressure"].columns, ("age", "g", "h")
        )
        self.assertEqual(
            scenarios["add_glucose"].columns, ("age", "s", "d", "g")
        )
        self.assertEqual(
            scenarios["add_hba1c"].columns, ("age", "s", "d", "h")
        )

    def test_selection_requires_balance_before_recall(self) -> None:
        """Reject all-high models that fail the class-balance requirement."""
        summary = pd.DataFrame(
            {
                "dataset": ["synthetic"] * 4,
                "model": ["dummy", "all_high", "balanced", "recall"],
                "macro_f1_mean": [0.4, 0.4, 0.8, 0.6],
                "high_risk_recall_mean": [1.0, 1.0, 0.8, 0.9],
                "severe_under_triage_mean": [0.0, 0.0, 0.2, 0.1],
                "pipeline_bytes_mean": [1, 1, 20, 10],
            }
        )
        self.assertEqual(
            select_shortlist(summary, 0.01, 2), ["recall", "balanced"]
        )
        self.assertEqual(select_shortlist(summary, 0.5, 2), [])

    def test_pressure_sensitivity_keeps_development_alignment(self) -> None:
        """Restore inconsistent pairs only for verified development IDs."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = "data/raw/tanzania_v1/maternal_dataset_csv.csv"
            path = root / relative
            path.parent.mkdir(parents=True)
            pd.DataFrame(
                {
                    "SN": [1, 2, 3, 4],
                    "blood_pressure_v1": ["70/90", "120/80", "60/100", "bad"],
                }
            ).to_csv(path, index=False)
            (root / "configs").mkdir()
            (root / "configs/protocol_v1.json").write_text(
                json.dumps({"datasets": {"tanzania": {"id_column": "SN"}}})
            )
            (root / "results/protocol").mkdir(parents=True)
            (root / "results/protocol/v1_summary.json").write_text(
                json.dumps(
                    {
                        "source_sha256": {
                            relative: hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest()
                        }
                    }
                )
            )
            features = pd.DataFrame(
                {
                    "systolic_mmhg": [120.0, np.nan, np.nan],
                    "diastolic_mmhg": [80.0, np.nan, np.nan],
                }
            )
            data = DevelopmentData(
                features,
                pd.DataFrame({"record_id": ["2", "1", "4"]}),
                [0, 1],
                "T3",
            )
            restored = restore_source_pressures("tanzania", data, root)
            self.assertEqual(len(restored), 3)
            self.assertEqual(
                restored.iloc[1].to_numpy().tolist(), [70.0, 90.0]
            )
            self.assertEqual(
                restored.iloc[0].to_numpy().tolist(), [120.0, 80.0]
            )
            self.assertTrue(restored.loc[2].isna().all())
            self.assertTrue(features.loc[1].isna().all())
            path.write_text("corrupted")
            with self.assertRaises(ValueError):
                restore_source_pressures("tanzania", data, root)

    def test_missingness_modes_and_oof_coverage(self) -> None:
        """Preserve training for validation-only masks and cover all rows."""
        x = pd.DataFrame({"age": np.tile([20.0, 30.0], 15)})
        metadata = pd.DataFrame(
            {
                "record_id": [str(i) for i in range(30)],
                "target": np.tile([0, 1], 15),
                "duplicate_group": [str(i) for i in range(30)],
                "partition": ["development"] * 30,
                "cv_fold": np.repeat(np.arange(5), 6),
            }
        )
        data = DevelopmentData(x, metadata, [0, 1], "T0")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ["validation_only", "train_and_validation"]:
                scenario = Scenario(mode, "missingness", ("age",), mode, 1, 11)
                rows, details = _evaluate_scenario(
                    data,
                    "synthetic",
                    scenario,
                    "decision_tree",
                    {"max_depth": 2},
                    {"seed": 42, "latency_warmup": 0, "latency_repeats": 1},
                    {"age": ["age"]},
                    x,
                    root,
                )
                self.assertEqual(len(rows), 5)
                self.assertIn("pooled_oof", details)
                expected = 0 if mode == "validation_only" else 24
                self.assertTrue(
                    all(
                        r["newly_masked_training_cells"] == expected
                        for r in rows
                    )
                )
                local = pd.read_csv(
                    root
                    / "results/predictions/resources_v1/synthetic"
                    / f"{mode}_decision_tree.csv"
                )
                self.assertEqual(len(local), 30)
                self.assertTrue(local["record_id"].is_unique)
                self.assertEqual(set(local["partition"]), {"development"})


if __name__ == "__main__":
    unittest.main()
