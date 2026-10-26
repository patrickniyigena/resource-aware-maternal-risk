"""Protect eligibility, feature isolation, grouping, and frozen outputs."""

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.preparation import TaskConfig, prepare_data
from maternal_risk.protocol import write_frozen
from maternal_risk.splitting import make_splits


def task_config(name: str) -> TaskConfig:
    """Read the repository's versioned task definition for synthetic tests."""
    config = json.loads((ROOT / "configs/protocol_v1.json").read_text())
    return config["datasets"][name]


def tanzania_fixture() -> pd.DataFrame:
    """Return synthetic records with duplicates and parsing edge cases."""
    return pd.DataFrame(
        {
            "SN": [1, 2, 3, 4],
            "Risk": ["low", "high", "low", "low"],
            "age": [20, 121, 30, 20],
            "body_temperature_v1": [36.5, "not_checked", 37, 36.5],
            "pulse_rate_v1": [80, 0, 90, 80],
            "blood_sugar_result_v1": [4.5, "negative", "no", 4.5],
            "blood_pressure_v1": ["110/70", "80/120", "bad", "110/70"],
            "mode_of_delivery": ["a", "b", "a", "a"],
            "pulse_rate_v2": [75, 95, 95, 75],
        }
    )


class PreparationTests(unittest.TestCase):
    """Check data semantics without downloading or exposing source data."""

    def test_parsing_preserves_rows_and_does_not_mutate_source(self) -> None:
        """Verify fixed parsing rules retain Tanzania's source cohort."""
        raw = tanzania_fixture()
        before = raw.copy(deep=True)
        prepared = prepare_data(raw, "tanzania", task_config("tanzania"))
        pd.testing.assert_frame_equal(raw, before)
        self.assertEqual(len(prepared.features), 4)
        self.assertTrue(prepared.features.loc[1, "age"] != 121)
        self.assertTrue(prepared.features.loc[1].isna().all())
        self.assertEqual(prepared.features.loc[0, "systolic_mmhg"], 110)
        self.assertNotIn("mode_of_delivery", prepared.features)
        self.assertNotIn("pulse_rate_v2", prepared.features)
        self.assertNotIn("SN", prepared.features)
        self.assertEqual(
            prepared.metadata.loc[0, "duplicate_group"],
            prepared.metadata.loc[3, "duplicate_group"],
        )

    def test_future_fields_do_not_change_features(self) -> None:
        """Verify post-baseline values cannot enter the selected inputs."""
        raw = tanzania_fixture()
        first = prepare_data(raw, "tanzania", task_config("tanzania"))
        raw["mode_of_delivery"] = "changed"
        raw["pulse_rate_v2"] = 999
        second = prepare_data(raw, "tanzania", task_config("tanzania"))
        pd.testing.assert_frame_equal(first.features, second.features)

    def test_input_reordering_preserves_prepared_alignment(self) -> None:
        """Verify canonical source-ID ordering stabilizes output rows."""
        raw = tanzania_fixture()
        first = prepare_data(raw, "tanzania", task_config("tanzania"))
        second = prepare_data(
            raw.iloc[::-1], "tanzania", task_config("tanzania")
        )
        pd.testing.assert_frame_equal(first.features, second.features)
        pd.testing.assert_frame_equal(first.metadata, second.metadata)

    def test_unknown_labels_and_duplicate_ids_fail(self) -> None:
        """Reject corrupted targets or ambiguous record identity."""
        raw = tanzania_fixture()
        raw.loc[0, "Risk"] = "mid"
        with self.assertRaises(ValueError):
            prepare_data(raw, "tanzania", task_config("tanzania"))
        raw = tanzania_fixture()
        raw.loc[0, "SN"] = 2
        with self.assertRaises(ValueError):
            prepare_data(raw, "tanzania", task_config("tanzania"))

    def test_bangladesh_eligibility_records_reasons(self) -> None:
        """Apply paper exclusions and retain units on the original scale."""
        task = task_config("bangladesh")
        raw = pd.DataFrame(
            {
                source: [25.0, 25.0]
                for source in task["numeric_columns"].values()
            }
        )
        raw["Patient ID"] = [1, 2]
        raw["Name"] = ["synthetic-a", "synthetic-b"]
        raw["Status"] = ["low risk", "high risk"]
        raw["Body Temperature(F) "] = [98.6, 50]
        raw["Systolic Blood Pressure(mm Hg)"] = [120, 120]
        raw["Diastolic Blood Pressure(mm Hg)"] = [80, 80]
        raw["Blood Glucose(Fasting hour-mg/dl)"] = [5.2, 5.2]
        result = prepare_data(raw, "bangladesh", task)
        self.assertEqual(len(result.features), 1)
        self.assertEqual(result.features.loc[0, "glucose_source"], 5.2)
        self.assertIn("temperature", str(result.exclusions.loc[0, "reason"]))
        self.assertEqual(result.metadata.loc[0, "target"], 0)

    def test_splits_preserve_groups_and_are_repeatable(self) -> None:
        """Verify test isolation, CV isolation, and deterministic splits."""
        metadata = pd.DataFrame(
            {
                "record_id": [str(i) for i in range(120)],
                "target": [(i // 2) % 3 for i in range(120)],
                "duplicate_group": [str(i // 2) for i in range(120)],
            }
        )
        first = make_splits(metadata, seed=42)
        second = make_splits(metadata, seed=42)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), len(metadata))
        self.assertEqual(
            first.groupby("duplicate_group")["partition"].nunique().max(), 1
        )
        self.assertEqual(
            first.groupby("duplicate_group")["cv_fold"].nunique().max(), 1
        )
        self.assertTrue(
            first.query("partition == 'test'").cv_fold.eq(-1).all()
        )
        self.assertEqual(
            set(first.query("partition == 'development'").cv_fold),
            set(range(5)),
        )

    def test_insufficient_groups_fail(self) -> None:
        """Reject a cohort that cannot support grouped validation."""
        metadata = pd.DataFrame(
            {
                "record_id": ["1", "2"],
                "target": [0, 1],
                "duplicate_group": ["a", "b"],
            }
        )
        with self.assertRaises(ValueError):
            make_splits(metadata, seed=42)

    def test_frozen_artifact_rejects_changes(self) -> None:
        """Protect existing split manifests against silent replacement."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            write_frozen(path, b"original")
            write_frozen(path, b"original")
            with self.assertRaises(ValueError):
                write_frozen(path, b"changed")
            self.assertEqual(path.read_bytes(), b"original")
