"""Exercise the dashboard without real records or a browser."""

import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from maternal_risk.data import ROOT
from maternal_risk.inference import Prediction


class DashboardTests(unittest.TestCase):
    """Check user flows using synthetic predictions and tracked aggregates."""

    def test_inference_results_guide_and_missing_model(self) -> None:
        """Navigate views and handle missing models without crashing."""
        app = AppTest.from_file(
            str(ROOT / "app/dashboard.py"), default_timeout=30
        )
        with patch(
            "maternal_risk.inference.predict_measurements",
            return_value=Prediction("low", {"low": 0.7, "high": 0.3}, ()),
        ):
            app.run(timeout=30)
            self.assertFalse(app.exception)
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertIn("low", app.subheader[0].value)
        with patch(
            "maternal_risk.inference.predict_measurements",
            side_effect=FileNotFoundError,
        ):
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertIn("unavailable", app.error[0].value)
        for page in ("Results", "Interpretation", "How to use"):
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception)

    def test_scenario_schema_and_reset(self) -> None:
        """Switch all scenarios and reset edited values and missing flags."""
        app = AppTest.from_file(
            str(ROOT / "app/dashboard.py"), default_timeout=30
        ).run(timeout=30)
        for dataset, sizes in (("tanzania", (3, 6)), ("bangladesh", (6, 8))):
            app.sidebar.selectbox[0].set_value(dataset).run()
            for tier, count in zip(("reduced", "full"), sizes, strict=True):
                app.sidebar.selectbox[1].set_value(tier).run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.number_input), count)
        app.number_input[0].set_value(42.0)
        app.checkbox[0].set_value(True)
        app.run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.number_input[0].value, 28.0)
        self.assertFalse(app.checkbox[0].value)

    def test_all_evidence_views_and_dataset_isolation(self) -> None:
        """Exercise each result mode and both explanation methods."""
        app = AppTest.from_file(
            str(ROOT / "app/dashboard.py"), default_timeout=30
        ).run()
        for dataset in ("tanzania", "bangladesh"):
            app.sidebar.selectbox[0].set_value(dataset).run()
            app.sidebar.radio[0].set_value("Results").run()
            for view in (
                "Held-out performance",
                "Calibration",
                "Resources",
                "Development tiers",
                "Development missingness",
                "Development ablations",
            ):
                app.selectbox(key="evidence_view").set_value(view).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertTrue(app.dataframe)
            app.sidebar.radio[0].set_value("Interpretation").run()
            for method in ("Grouped SHAP", "Permutation importance"):
                app.selectbox(key="explanation_method").set_value(method).run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)

    def test_invalid_input_and_evidence_failure(self) -> None:
        """Surface validation/provenance errors as actionable UI states."""
        app = AppTest.from_file(
            str(ROOT / "app/dashboard.py"), default_timeout=30
        ).run()
        app.number_input[0].set_value(0.0)
        app.button[1].click().run()
        self.assertFalse(app.exception)
        self.assertIn("positive", app.error[0].value)
        with patch(
            "maternal_risk.dashboard_data.load_evidence",
            side_effect=ValueError("checksum differs"),
        ):
            app.sidebar.radio[0].set_value("Results").run()
            self.assertFalse(app.exception)
            self.assertIn("checksum", app.error[0].value)
