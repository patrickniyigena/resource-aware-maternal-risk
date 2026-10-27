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
        for page in ("Results", "How to use"):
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
