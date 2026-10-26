"""Protect the immutable final-evaluation plan and result provenance gates."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from maternal_risk.review_validation import (
    freeze_evaluation_plan,
    verify_review_outputs,
)


class ReviewValidationTests(unittest.TestCase):
    """Test freeze safeguards without source datasets or fitted models."""

    def test_existing_plan_cannot_be_silently_changed(self) -> None:
        """Keep repeated freezes stable and reject changed selections."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in [
                "configs/protocol_v1.json",
                "configs/baselines_v1.json",
                "configs/review_v1.json",
                "results/protocol/v1_summary.json",
                "results/review/calibration_metadata.json",
                "results/review/explanation_metadata.json",
                "results/review/selected_recipes.json",
            ]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('{"recipes": [], "test_evaluated": false}\n')
            with patch(
                "maternal_risk.review_validation.verify_review_outputs"
            ):
                plan = freeze_evaluation_plan(root)
                before = plan.read_bytes()
                self.assertEqual(
                    freeze_evaluation_plan(root).read_bytes(), before
                )
                selected = root / "results/review/selected_recipes.json"
                selected.write_text(
                    '{"recipes": [{"candidate": "changed"}]}\n'
                )
                with self.assertRaises(ValueError):
                    freeze_evaluation_plan(root)
                self.assertEqual(plan.read_bytes(), before)

    def test_failed_verification_never_writes_plan(self) -> None:
        """Do not freeze selections when the evidence fails validation."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch(
                "maternal_risk.review_validation.verify_review_outputs",
                side_effect=ValueError("Changed evidence"),
            ):
                with self.assertRaises(ValueError):
                    freeze_evaluation_plan(root)
            self.assertFalse(
                (root / "configs/final_evaluation_v1.json").exists()
            )

    def test_modified_explanation_input_fails_before_analysis(self) -> None:
        """Reject a source hash mismatch before reading prediction records."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "results/review"
            output.mkdir(parents=True)
            (root / "changed.py").write_text("changed")
            metadata = {
                "test_predictions_generated": False,
                "input_and_code_sha256": {"changed.py": "0" * 64},
            }
            (output / "explanation_metadata.json").write_text(
                json.dumps(metadata)
            )
            with patch(
                "maternal_risk.review_validation.verify_calibration_outputs",
                return_value={},
            ):
                with self.assertRaisesRegex(ValueError, "input/code changed"):
                    verify_review_outputs(root)


if __name__ == "__main__":
    unittest.main()
