"""Explain selected development candidates using verified fold-local models."""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.explanations import (
    ProbabilityFunction,
    exact_group_shapley,
    grouped_permutation,
)
from maternal_risk.modeling import load_development
from maternal_risk.provenance import text_sha256

LOGGER = logging.getLogger(__name__)


def verify_calibration_outputs(root: Path = ROOT) -> dict[str, Any]:
    """Verify calibration provenance and local model/prediction fingerprints.

    Args:
        root: Repository containing a completed development calibration run.

    Returns:
        Parsed heterogeneous provenance metadata after verification.

    Raises:
        ValueError: If any code, configuration, result, model, or OOF changed.
    """
    output = root / "results/review"
    metadata = json.loads((output / "calibration_metadata.json").read_bytes())
    if metadata["test_predictions_generated"]:
        raise ValueError("Development review must not evaluate test records")
    hashes = dict(metadata["input_and_code_sha256"])
    hashes.update(
        {
            f"results/review/{key}": value
            for key, value in metadata["output_sha256"].items()
        }
    )
    for name, expected in hashes.items():
        if text_sha256(root / name) != expected:
            raise ValueError(f"Calibration provenance differs: {name}")
    for category in ["model_sha256", "oof_sha256", "inner_split_sha256"]:
        for name, expected in metadata[category].items():
            if (
                hashlib.sha256((root / name).read_bytes()).hexdigest()
                != expected
            ):
                raise ValueError(f"Local review artifact changed: {name}")
    return metadata


def _probability_function(estimator: Any) -> ProbabilityFunction:
    """Adapt the sklearn estimator boundary to a typed probability callable."""

    def predict(features: pd.DataFrame) -> np.ndarray:
        """Return class probabilities from the complete fitted estimator."""
        return np.asarray(estimator.predict_proba(features), dtype=float)

    return predict


def run_review_explanations(root: Path = ROOT) -> None:
    """Explain all selected candidates without fitting on validation records.

    Args:
        root: Repository with completed calibration and local fold estimators.

    Raises:
        ValueError: If provenance or local prediction alignment is invalid.
        AssertionError: If fold probabilities or attribution additivity differ.
    """
    verify_calibration_outputs(root)
    output = root / "results/review"
    local_dir = root / "results/predictions/review_v1"
    settings = json.loads((root / "configs/review_v1.json").read_bytes())
    definitions = json.loads((root / "configs/resources_v1.json").read_bytes())
    selection = json.loads((output / "selected_recipes.json").read_bytes())
    permutation_rows = []
    shap_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []
    case_rows: list[dict[str, Any]] = []
    case_counts: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    local_hashes: dict[str, str] = {}
    for recipe in selection["recipes"]:
        dataset, candidate = recipe["dataset"], recipe["candidate"]
        data = load_development(dataset, root)
        x = data.features[recipe["columns"]]
        y = data.metadata["target"].to_numpy(dtype=np.int64)
        folds = data.metadata["cv_fold"].to_numpy()
        groups = {
            name: columns
            for name, columns in definitions["groups"][dataset].items()
            if set(columns).issubset(x.columns)
        }
        oof_path = local_dir / f"{dataset}_{candidate}.csv"
        oof = pd.read_csv(
            oof_path, dtype={"record_id": str, "duplicate_group": str}
        )
        for column in data.metadata:
            pd.testing.assert_series_equal(oof[column], data.metadata[column])
        probability_columns = [
            f"probability_{label}" for label in data.classes
        ]
        for fold in sorted(np.unique(folds)):
            train = np.flatnonzero(folds != fold)
            valid = np.flatnonzero(folds == fold)
            estimator = joblib.load(
                root / f"models/review_v1/{dataset}_{candidate}_{fold}.joblib"
            )
            predict = _probability_function(estimator)
            probabilities = predict(x.iloc[valid])
            np.testing.assert_allclose(
                probabilities,
                oof.iloc[valid][probability_columns].to_numpy(),
                atol=1e-12,
                rtol=1e-12,
            )
            common = {
                "dataset": dataset,
                "stratum": recipe["stratum"],
                "candidate": candidate,
                "fold": int(fold),
            }
            permutation = grouped_permutation(
                predict,
                x.iloc[valid],
                y[valid],
                data.classes,
                groups,
                settings["permutation_repeats"],
                settings["seed"] + int(fold),
            )
            permutation_rows.append(permutation.assign(**common))
            rng = np.random.default_rng(settings["seed"] + int(fold))
            random_rows = rng.choice(
                valid,
                min(settings["explanation_sample_size"], len(valid)),
                replace=False,
            )
            predictions = np.asarray(data.classes)[
                probabilities.argmax(axis=1)
            ]
            correct = valid[
                (y[valid] == data.classes[-1])
                & (predictions == data.classes[-1])
            ]
            severe = valid[
                (y[valid] == data.classes[-1])
                & (predictions == data.classes[0])
            ]
            cases = {
                "correct_high": int(correct[0]) if len(correct) else None,
                "high_to_low": int(severe[0]) if len(severe) else None,
                "lowest_confidence": int(
                    valid[np.argmin(probabilities.max(axis=1))]
                ),
            }
            for name, index in cases.items():
                case_counts.append(
                    {
                        **common,
                        "case_type": name,
                        "available": index is not None,
                    }
                )
            chosen = list(map(int, random_rows)) + [
                index for index in cases.values() if index is not None
            ]
            sample = x.iloc[chosen]
            local_cases = (
                data.metadata.iloc[chosen].copy().reset_index(drop=True)
            )
            local_cases["sample_type"] = ["random"] * len(random_rows) + [
                name for name, index in cases.items() if index is not None
            ]
            for column in x:
                local_cases[column] = sample[column].to_numpy()
            importance_by_background = []
            for background_seed in settings["background_seeds"]:
                background_rng = np.random.default_rng(
                    background_seed + int(fold)
                )
                background_rows = background_rng.choice(
                    train,
                    min(settings["background_size"], len(train)),
                    replace=False,
                )
                if set(background_rows) & set(valid):
                    raise ValueError(
                        "Explanation background enters validation"
                    )
                start = time.perf_counter()
                explanation = exact_group_shapley(
                    predict, sample, x.iloc[background_rows], groups
                )
                elapsed = time.perf_counter() - start
                random_values = explanation.values.iloc[: len(random_rows)]
                importance_by_background.append(random_values.abs().mean())
                for group in groups:
                    shap_rows.append(
                        {
                            **common,
                            "background_seed": background_seed,
                            "group": group,
                            "random_sample_n": len(random_rows),
                            "mean_abs_shap": float(
                                random_values[group].abs().mean()
                            ),
                            "mean_signed_shap": float(
                                random_values[group].mean()
                            ),
                        }
                    )
                audit_rows.append(
                    {
                        **common,
                        "background_seed": background_seed,
                        "background_n": len(background_rows),
                        "random_sample_n": len(random_rows),
                        "case_sample_n": len(chosen) - len(random_rows),
                        "max_additivity_error": (
                            explanation.max_additivity_error
                        ),
                        "explanation_seconds": elapsed,
                        "seconds_per_record": elapsed / len(chosen),
                    }
                )
                local = local_cases.copy()
                local["base_probability"] = explanation.base_value
                local["high_probability"] = explanation.predictions
                local["prediction"] = oof.iloc[chosen]["prediction"].to_numpy()
                for group in groups:
                    local[f"shap_{group}"] = explanation.values[
                        group
                    ].to_numpy()
                path = local_dir / (
                    f"{dataset}_{candidate}_{fold}_shap_{background_seed}.csv"
                )
                local.to_csv(path, index=False)
                local_hashes[path.relative_to(root).as_posix()] = (
                    hashlib.sha256(path.read_bytes()).hexdigest()
                )
                background_path = local_dir / (
                    f"{dataset}_{candidate}_{fold}_background_"
                    f"{background_seed}.csv"
                )
                data.metadata.iloc[background_rows].to_csv(
                    background_path, index=False
                )
                local_hashes[background_path.relative_to(root).as_posix()] = (
                    hashlib.sha256(background_path.read_bytes()).hexdigest()
                )
                if background_seed == settings["background_seeds"][0]:
                    for index in range(len(random_rows), len(chosen)):
                        for group in groups:
                            case_rows.append(
                                {
                                    **common,
                                    "case_type": local_cases.iloc[index][
                                        "sample_type"
                                    ],
                                    "group": group,
                                    "attribution": float(
                                        explanation.values.iloc[index][group]
                                    ),
                                    "base_probability": explanation.base_value,
                                    "high_probability": float(
                                        explanation.predictions[index]
                                    ),
                                }
                            )
            first, second = importance_by_background
            stability_rows.append(
                {
                    **common,
                    "group_rank_correlation": float(
                        first.rank().corr(second.rank())
                    ),
                    "mean_absolute_importance_difference": float(
                        (first - second).abs().mean()
                    ),
                }
            )
            LOGGER.info("Explained %s %s fold %s", dataset, candidate, fold)
    pd.concat(permutation_rows).to_csv(
        output / "permutation_folds.csv", index=False
    )
    pd.DataFrame(shap_rows).to_csv(output / "shap_folds.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(
        output / "background_stability.csv", index=False
    )
    pd.DataFrame(audit_rows).to_csv(
        output / "explanation_audit.csv", index=False
    )
    pd.DataFrame(case_counts).to_csv(
        output / "case_availability.csv", index=False
    )
    cases_frame = pd.DataFrame(case_rows)
    if not cases_frame.empty:
        aggregate = (
            cases_frame.groupby(
                ["dataset", "stratum", "candidate", "case_type", "group"]
            )[["attribution", "base_probability", "high_probability"]]
            .mean()
            .reset_index()
        )
        counts = (
            cases_frame.groupby(["dataset", "candidate", "case_type", "group"])
            .size()
            .rename("case_n")
            .reset_index()
        )
        aggregate = aggregate.merge(
            counts,
            on=["dataset", "candidate", "case_type", "group"],
            validate="one_to_one",
        )
        aggregate.loc[
            aggregate["case_n"].lt(3),
            ["attribution", "base_probability", "high_probability"],
        ] = np.nan
        aggregate.to_csv(output / "case_attribution_summary.csv", index=False)
    files = [
        "permutation_folds.csv",
        "shap_folds.csv",
        "background_stability.csv",
        "explanation_audit.csv",
        "case_availability.csv",
        "case_attribution_summary.csv",
    ]
    sources = [
        "configs/review_v1.json",
        "configs/resources_v1.json",
        "results/review/calibration_metadata.json",
        "src/maternal_risk/explanations.py",
        "src/maternal_risk/review_explanations.py",
    ]
    metadata = {
        "test_predictions_generated": False,
        "input_and_code_sha256": {
            name: text_sha256(root / name) for name in sources
        },
        "output_sha256": {name: text_sha256(output / name) for name in files},
        "local_sha256": local_hashes,
        "output_space": "high-risk probability of complete fitted pipeline",
        "algorithm": (
            "exact grouped interventional Shapley enumeration; "
            "empirical training backgrounds"
        ),
        "random_examples_per_recipe": settings["explanation_sample_size"] * 5,
    }
    (output / "explanation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
