"""Local HTTP interface to frozen models and verified aggregate evidence.

No training or input persistence occurs here. Any is confined to heterogeneous
recipe/evidence JSON, whose schema is owned by the existing research pipeline.
"""

import json
from dataclasses import asdict
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, StrictFloat, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

from maternal_risk import tanzania_glucose
from maternal_risk.dashboard_data import explanation_summary, load_evidence
from maternal_risk.data import ROOT
from maternal_risk.glucose_extension import (
    MODEL_PATH,
    glucose_recipe,
    predict_glucose,
)
from maternal_risk.inference import get_recipe, predict_measurements

Dataset = Literal["tanzania", "bangladesh"]
Stratum = Literal["full", "reduced"]
Evidence = Literal[
    "metrics",
    "intervals",
    "reliability",
    "resources",
    "tiers",
    "missingness",
    "shap",
    "permutation",
    "stability",
]
FIELDS = {
    "age": ("Age", "years", 28.0),
    "temperature_f": ("Temperature", "degrees F", 98.0),
    "temperature_source": ("Temperature", "source units unresolved", 36.5),
    "pulse_bpm": ("Pulse", "beats/min", 80.0),
    "systolic_mmhg": ("Systolic pressure", "mmHg", 120.0),
    "diastolic_mmhg": ("Diastolic pressure", "mmHg", 80.0),
    "bmi": ("Body mass index", "kg/m2", 23.0),
    "hba1c_source": ("HbA1c", "source units unresolved", 40.0),
    "glucose_source": ("Glucose", "source units unresolved", 6.0),
}


class PredictionRequest(BaseModel):
    """Strict JSON input; omitted/null fields mean explicitly missing."""

    model_config = ConfigDict(extra="forbid")
    dataset: Dataset
    stratum: Literal["full", "reduced", "glucose"]
    values: dict[str, StrictFloat | StrictInt | None]


app = FastAPI(title="Maternal Risk Research", docs_url=None, redoc_url=None)
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["127.0.0.1", "localhost", "testserver"],
)


@app.get("/api/context")
def context() -> dict[str, Any]:
    """Return verified recipe schemas and synthetic defaults for all scenarios.

    Returns:
        Dataset-specific recipes, field units, and local model availability.

    Raises:
        HTTPException: If shared recipe provenance is missing or invalid.
    """
    result: dict[str, Any] = {}
    try:
        for dataset in ("tanzania", "bangladesh"):
            result[dataset] = {}
            for stratum in ("full", "reduced", "glucose"):
                recipe = (
                    (
                        tanzania_glucose.glucose_recipe()
                        if dataset == "tanzania"
                        else glucose_recipe()
                    )
                    if stratum == "glucose"
                    else get_recipe(dataset, stratum)
                )
                result[dataset][stratum] = {
                    "recipe": recipe,
                    "available": (
                        ROOT
                        / (
                            (
                                tanzania_glucose.MODEL_PATH
                                if dataset == "tanzania"
                                else MODEL_PATH
                            )
                            if stratum == "glucose"
                            else f"models/final_v1/{dataset}_{stratum}.joblib"
                        )
                    ).is_file(),
                    "fields": [
                        {
                            "key": key,
                            "label": FIELDS[key][0],
                            "unit": FIELDS[key][1],
                            "example": FIELDS[key][2],
                        }
                        for key in recipe["columns"]
                    ],
                }
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(
            503,
            "Recipe evidence is unavailable or changed. Check the "
            "trusted checkout and reproduce the matching artifacts.",
        ) from exc
    return result


@app.get("/api/evidence/{dataset}/{name}")
def evidence(dataset: Dataset, name: Evidence) -> list[dict[str, Any]]:
    """Read verified, dataset-filtered aggregates as standards-compliant JSON.

    Args:
        dataset: Task whose labels and measurements must remain separate.
        name: Allowlisted aggregate table identifier.

    Returns:
        Rows with undefined numerical values represented as null.

    Raises:
        HTTPException: If aggregate provenance is missing or changed.
    """
    try:
        frame = load_evidence(name, dataset)
        return json.loads(frame.to_json(orient="records"))
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(
            503,
            "Evidence is unavailable or failed its provenance check. "
            "Restore the matching tracked results before continuing.",
        ) from exc


@app.get("/api/explanations/{dataset}/{stratum}/{method}")
def explanations(
    dataset: Dataset,
    stratum: Stratum,
    method: Literal["shap", "permutation"],
) -> list[dict[str, Any]]:
    """Summarize importance by fold, preserving the research weighting.

    Args:
        dataset: Supported dataset key.
        stratum: Full or reduced frozen scenario.
        method: Grouped SHAP magnitude or permutation macro-F1 drop.

    Returns:
        Group means, sample fold standard deviations, and fold counts.

    Raises:
        HTTPException: If explanation evidence is unavailable or changed.
    """
    try:
        frame = load_evidence(method, dataset)
        metric = "mean_abs_shap" if method == "shap" else "macro_f1_drop"
        summary = explanation_summary(
            frame.loc[frame["stratum"].eq(stratum)], metric
        ).reset_index()
        return json.loads(summary.to_json(orient="records"))
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(
            503, "Explanation evidence is unavailable."
        ) from exc


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    """Validate measurements and return a verified saved-pipeline prediction.

    Args:
        request: Dataset, scenario, and numeric or explicitly missing inputs.

    Returns:
        Predicted label, class probabilities, and imputed field names.

    Raises:
        HTTPException: For invalid inputs or missing/changed model artifacts.
    """
    try:
        if request.stratum == "glucose":
            predictor = (
                tanzania_glucose.predict_glucose
                if request.dataset == "tanzania"
                else predict_glucose
            )
            return asdict(predictor(request.dataset, request.values))
        return asdict(
            predict_measurements(
                request.dataset, request.stratum, request.values
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            503,
            "The local model is unavailable. Reproduce or restore "
            "the matching models/final_v1 artifacts. Research views "
            "remain available without models.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, KeyError) as exc:
        raise HTTPException(
            503, "The saved model could not be loaded."
        ) from exc


@app.get("/")
def index() -> FileResponse:
    """Serve the custom dashboard without exposing repository data files."""
    return FileResponse(ROOT / "app/web/index.html")


app.mount("/assets", StaticFiles(directory=ROOT / "app/web"), name="assets")
