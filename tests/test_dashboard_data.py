"""Protect verified aggregate loading and fold-level display summaries."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from maternal_risk.dashboard_data import (
    TABLES,
    explanation_summary,
    load_evidence,
)


class DashboardDataTests(unittest.TestCase):
    """No private artifacts are required to browse tracked evidence."""

    def test_all_tables_are_filtered_to_one_dataset(self) -> None:
        """Verify every exposed artifact and retain only the selected task."""
        for dataset in ("tanzania", "bangladesh"):
            for table in TABLES:
                result = load_evidence(table, dataset)
                self.assertFalse(result.empty, table)
                self.assertEqual(set(result["dataset"]), {dataset})
        with self.assertRaises(ValueError):
            load_evidence("../../private", "tanzania")

    def test_corrupt_output_or_missing_metadata_is_rejected(self) -> None:
        """Never render changed aggregate bytes as the original evidence."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "results/final"
            output.mkdir(parents=True)
            payload = b'[{"dataset":"tanzania","n":2}]'
            (output / "metrics.json").write_bytes(payload)
            (output / "metadata.json").write_text(
                json.dumps(
                    {
                        "inputs": {},
                        "outputs": {
                            "results/final/metrics.json": hashlib.sha256(
                                payload
                            ).hexdigest()
                        },
                    }
                )
            )
            self.assertEqual(
                load_evidence("metrics", "tanzania", root).iloc[0]["n"], 2
            )
            (output / "metrics.json").write_bytes(payload.replace(b"2", b"3"))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_evidence("metrics", "tanzania", root)
            (output / "metadata.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_evidence("metrics", "tanzania", root)

    def test_public_clone_omits_only_private_documents(self) -> None:
        """Missing docs are optional; missing public inputs still fail."""
        from maternal_risk.data import ROOT

        original_exists = Path.exists

        def without_docs(path: Path) -> bool:
            return False if "docs" in path.parts else original_exists(path)

        with patch.object(Path, "exists", without_docs):
            for table in TABLES:
                self.assertFalse(load_evidence(table, "tanzania").empty)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results/final"
            output.mkdir(parents=True)
            (output / "metadata.json").write_bytes(
                (ROOT / "results/final/metadata.json").read_bytes()
            )
            with self.assertRaises(FileNotFoundError):
                load_evidence("metrics", "tanzania", root)

    def test_repeats_do_not_overweight_a_fold(self) -> None:
        """Average repeats within folds before equal-weight fold summaries."""
        frame = pd.DataFrame(
            {
                "group": ["age"] * 4,
                "fold": [0, 0, 0, 1],
                "effect": [1.0, 1.0, 1.0, 3.0],
            }
        )
        result = explanation_summary(frame, "effect")
        self.assertEqual(result.loc["age", "mean"], 2.0)
        self.assertEqual(result.loc["age", "folds"], 2)
