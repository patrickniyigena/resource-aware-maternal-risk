"""Verify the HTTP boundary without storing or exposing patient records."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from maternal_risk.inference import Prediction
from maternal_risk.web_api import app


class WebApiTests(unittest.TestCase):
    """Protect schema isolation, provenance, and failure handling."""

    def setUp(self) -> None:
        """Create an in-process client for the local-only application."""
        self.client = TestClient(app)

    def test_shell_and_all_recipe_schemas(self) -> None:
        """Serve the custom shell and the four verified scenario schemas."""
        self.assertIn("Research Studio", self.client.get("/").text)
        response = self.client.get("/api/context")
        self.assertEqual(response.status_code, 200)
        context = response.json()
        for dataset, expected in (
            ("tanzania", (6, 3)),
            ("bangladesh", (8, 6)),
        ):
            for stratum, count in zip(
                ("full", "reduced"), expected, strict=True
            ):
                fields = context[dataset][stratum]["fields"]
                self.assertEqual(len(fields), count)
        self.assertEqual(
            self.client.get("/data/raw/test.csv").status_code, 404
        )

    def test_aggregate_isolation_and_null_serialization(self) -> None:
        """Return only the requested dataset and encode empty bins as null."""
        for dataset in ("tanzania", "bangladesh"):
            for name in (
                "metrics",
                "intervals",
                "reliability",
                "resources",
                "tiers",
                "missingness",
                "stability",
            ):
                response = self.client.get(f"/api/evidence/{dataset}/{name}")
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.json())
                self.assertTrue(
                    all(row["dataset"] == dataset for row in response.json())
                )
                self.assertNotIn("NaN", response.text)
        self.assertEqual(
            self.client.get("/api/evidence/other/metrics").status_code, 422
        )
        self.assertEqual(
            self.client.get("/api/evidence/tanzania/private").status_code, 422
        )

    def test_prediction_contract_and_rejected_values(self) -> None:
        """Preserve missing markers and reject input coercion."""
        payload = {
            "dataset": "tanzania",
            "stratum": "reduced",
            "values": {"age": 28, "pulse_bpm": None},
        }
        with patch("maternal_risk.web_api.predict_measurements") as predict:
            predict.return_value = Prediction(
                "high", {"low": 0.2, "high": 0.8}, ("pulse_bpm",)
            )
            response = self.client.post("/api/predict", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["missing"], ["pulse_bpm"])
            self.assertIsNone(predict.call_args.args[2]["pulse_bpm"])
        bad_values: tuple[object, ...] = (True, "28", [], {})
        for value in bad_values:
            payload["values"] = {"age": value}
            self.assertEqual(
                self.client.post("/api/predict", json=payload).status_code,
                422,
            )
        for values in ({"age": -1}, {"age": None}, {"unknown": 2}):
            payload["values"] = values
            self.assertEqual(
                self.client.post("/api/predict", json=payload).status_code,
                422,
            )

    def test_missing_model_and_tampered_evidence(self) -> None:
        """Expose failures instead of predictions or stale charts."""
        with patch(
            "maternal_risk.web_api.predict_measurements",
            side_effect=FileNotFoundError,
        ):
            response = self.client.post(
                "/api/predict",
                json={
                    "dataset": "tanzania",
                    "stratum": "reduced",
                    "values": {"age": 28},
                },
            )
            self.assertEqual(response.status_code, 503)
            self.assertIn("Research views", response.json()["detail"])
        with patch(
            "maternal_risk.web_api.load_evidence",
            side_effect=ValueError("checksum"),
        ):
            response = self.client.get("/api/evidence/tanzania/metrics")
            self.assertEqual(response.status_code, 503)
            self.assertIn("provenance", response.json()["detail"])

    def test_explanation_fold_summaries(self) -> None:
        """Expose group means with the original five-fold weighting."""
        for dataset in ("tanzania", "bangladesh"):
            for stratum in ("full", "reduced"):
                for method in ("shap", "permutation"):
                    response = self.client.get(
                        f"/api/explanations/{dataset}/{stratum}/{method}"
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertTrue(
                        all(row["folds"] == 5 for row in response.json())
                    )


if __name__ == "__main__":
    unittest.main()
