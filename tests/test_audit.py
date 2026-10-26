"""Regression tests for missingness, duplicate, and source integrity rules."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from maternal_risk.acquisition import FileChecksum, verify_file
from maternal_risk.audit import duplicate_summary, normalized_missing
from maternal_risk.data import bangladesh_paper_flags


class AuditTests(unittest.TestCase):
    """Protect audit semantics using synthetic records and local files."""

    def test_missing_tokens_do_not_erase_negative_results_or_zero(
        self,
    ) -> None:
        """Verify missing tokens do not erase negative results or zero."""
        values = pd.Series(
            [None, "not_checked", " ", "no", "negative", 0, "5.1"]
        )
        self.assertEqual(
            normalized_missing(values).tolist(),
            [True, True, True, False, False, False, False],
        )

    def test_paper_filter_boundaries_and_overlapping_rules(self) -> None:
        """Verify paper filter boundaries and overlapping rules."""
        df = pd.DataFrame(
            {
                "Age": [100, 101, 25, 25],
                "Body Temperature(F) ": [95, 94, 105, 106],
                "Diastolic Blood Pressure(mm Hg)": [50, 49, 50, 80],
            }
        )
        before = df.copy(deep=True)
        self.assertEqual(
            bangladesh_paper_flags(df).any(axis=1).tolist(),
            [False, True, False, True],
        )
        pd.testing.assert_frame_equal(df, before)

    def test_duplicate_features_can_have_conflicting_labels(self) -> None:
        """Verify duplicate features can have conflicting labels."""
        df = pd.DataFrame(
            {
                "Patient ID": [1, 2, 3],
                "Name": ["a", "b", "c"],
                "Age": [20, 20, 30],
                "Status": ["low risk", "high risk", "low risk"],
            }
        )
        result = duplicate_summary(df, "bangladesh")
        self.assertEqual(result["duplicate_feature_rows_excess"], 1)
        self.assertEqual(result["conflicting_label_feature_groups"], 1)
        self.assertEqual(result["duplicate_nonidentifier_rows_excess"], 0)

    def test_checksum_rejects_same_length_corruption(self) -> None:
        """Verify checksum rejects same length corruption."""
        blob = b"abc"
        entry: FileChecksum = {
            "bytes": 3,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "source_checksum": "md5:" + hashlib.md5(blob).hexdigest(),
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.csv"
            path.write_bytes(blob)
            self.assertTrue(verify_file(path, entry))
            path.write_bytes(b"abd")
            with self.assertRaises(ValueError):
                verify_file(path, entry)


if __name__ == "__main__":
    unittest.main()
