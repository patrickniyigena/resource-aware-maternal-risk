"""Frozen held-out evaluation and paired duplicate-group uncertainty.

Any annotations are limited to heterogeneous model and JSON boundaries.
"""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from maternal_risk.calibration import (
    build_calibrator,
    calibration_splits,
    probability_diagnostics,
    reliability_table,
)
from maternal_risk.data import ROOT
from maternal_risk.evaluation import classification_metrics
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.provenance import text_sha256
from maternal_risk.review_validation import verify_review_outputs

METRICS = (
    "macro_f1",
    "high_risk_recall",
    "severe_under_triage",
    "high_to_mid",
    "log_loss",
    "brier_multiclass",
    "brier_high",
)


def group_resamples(
    groups: NDArray[np.str_],
    count: int,
    seed: int,
) -> list[NDArray[np.int64]]:
    """Sample whole duplicate groups with replacement.

    Args:
        groups: Nonempty row-aligned duplicate identifiers.
        count: Positive number of replicates.
        seed: Generator seed.

    Returns:
        Row indices retaining every occurrence of each sampled group.

    Raises:
        ValueError: If groups or replicate count are invalid.
    """
    if groups.ndim != 1 or not groups.size or count < 1:
        raise ValueError("Nonempty groups and positive count required")
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    return [
        np.concatenate(
            [members[i] for i in rng.integers(len(members), size=len(members))]
        )
        for _ in range(count)
    ]


def _metrics(
    truth: NDArray[np.int64],
    p: NDArray[np.float64],
    classes: list[int],
) -> dict[str, Any]:
    predicted = np.asarray(classes)[p.argmax(axis=1)]
    return {
        **classification_metrics(truth, predicted, p, classes),
        **probability_diagnostics(truth, p, classes),
    }


def paired_intervals(
    truth: NDArray[np.int64],
    groups: NDArray[np.str_],
    probabilities: dict[str, NDArray[np.float64]],
    classes: list[int],
    count: int = 1000,
    seed: int = 20261026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute paired percentile intervals conditional on fitted models.

    Args:
        truth: Held-out labels in row order.
        groups: Duplicate identifiers aligned with truth.
        probabilities: Full and reduced probabilities in declared order.
        classes: Complete ascending class set, including absent classes.
        count: Number of duplicate-group bootstrap draws.
        seed: Reproducible random seed shared across model comparisons.

    Returns:
        Aggregate replicate metrics and 95% intervals, including reduced
        minus full differences. Undefined rates are excluded and counted.

    Raises:
        ValueError: If inputs are misaligned or model keys differ.
    """
    if truth.shape != groups.shape or set(probabilities) != {
        "full",
        "reduced",
    }:
        raise ValueError("Aligned arrays and full/reduced models required")
    points = {
        key: _metrics(truth, p, classes) for key, p in probabilities.items()
    }
    rows = []
    for replicate, indices in enumerate(group_resamples(groups, count, seed)):
        values = {
            key: _metrics(truth[indices], p[indices], classes)
            for key, p in probabilities.items()
        }
        for metric in METRICS:
            full, reduced = (values[k][metric] for k in ("full", "reduced"))
            delta = None if full is None or reduced is None else reduced - full
            for comparison, value in (
                ("full", full),
                ("reduced", reduced),
                ("delta", delta),
            ):
                rows.append(
                    {
                        "replicate": replicate,
                        "metric": metric,
                        "comparison": comparison,
                        "value": value,
                    }
                )
    draws = pd.DataFrame(rows)
    intervals = []
    for (comparison_key, metric_key), frame in draws.groupby(
        ["comparison", "metric"]
    ):
        comparison, metric = str(comparison_key), str(metric_key)
        finite = frame["value"].dropna()
        if comparison == "delta":
            full, reduced = (points[k][metric] for k in ("full", "reduced"))
            point = None if full is None or reduced is None else reduced - full
        else:
            point = points[comparison][metric]
        intervals.append(
            {
                "comparison": comparison,
                "metric": metric,
                "estimate": point,
                "lower": finite.quantile(0.025) if len(finite) else None,
                "upper": finite.quantile(0.975) if len(finite) else None,
                "valid_replicates": len(finite),
                "total_replicates": count,
            }
        )
    return draws, pd.DataFrame(intervals)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _artifact_sha256(path: Path) -> str:
    if path.suffix == ".joblib":
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return text_sha256(path)


def verify_final_outputs(root: Path = ROOT) -> dict[str, Any]:
    """Verify saved evaluation inputs and outputs without accessing test rows.

    Args:
        root: Repository root containing the completed evaluation.

    Returns:
        Verified completion metadata.

    Raises:
        ValueError: If an input or output checksum differs.
        FileNotFoundError: If the run is incomplete or artifacts are missing.
    """
    metadata = json.loads((root / "results/final/metadata.json").read_text())
    for relative, expected in metadata["inputs"].items():
        if text_sha256(root / relative) != expected:
            raise ValueError(f"Final input changed: {relative}")
    for relative, expected in metadata["outputs"].items():
        if (
            hashlib.sha256((root / relative).read_bytes()).hexdigest()
            != expected
        ):
            raise ValueError(f"Final output changed: {relative}")
    return metadata


def run_final_evaluation(root: Path = ROOT) -> dict[str, Any]:
    """Refit frozen recipes, then evaluate held-out data exactly once per run.

    Args:
        root: Repository root with verified development and test partitions.

    Returns:
        Completion metadata; repeated calls verify existing saved outputs.

    Raises:
        ValueError: If provenance or class order is invalid.
        FileExistsError: If a previous evaluation started but did not finish.
    """
    destination = root / "results/final"
    if (destination / "metadata.json").exists():
        return verify_final_outputs(root)
    plan = json.loads((root / "configs/final_evaluation_v1.json").read_text())
    verify_review_outputs(root)
    inputs = dict(plan["provenance"])
    for relative, expected in inputs.items():
        if text_sha256(root / relative) != expected:
            raise ValueError(f"Frozen provenance differs: {relative}")
    for relative in [
        "configs/final_evaluation_v1.json",
        "docs/FINAL_METHODS.md",
        "src/maternal_risk/final_evaluation.py",
        "src/maternal_risk/modeling.py",
        "src/maternal_risk/calibration.py",
        "src/maternal_risk/evaluation.py",
    ]:
        inputs[relative] = text_sha256(root / relative)
    destination.mkdir(parents=True, exist_ok=True)
    # Exclusive marker prevents accidental repetition after a partial run.
    with (destination / "started.json").open("x", encoding="utf-8") as stream:
        json.dump({"inputs": inputs}, stream, indent=2)
    local = root / "models/final_v1"
    local.mkdir(parents=True, exist_ok=True)
    models: dict[tuple[str, str], Any] = {}
    artifacts = [destination / "started.json"]
    timing = []
    for recipe in plan["recipes"]:
        dataset, stratum = recipe["dataset"], recipe["stratum"]
        development = load_development(dataset, root)
        labels = development.metadata["target"].to_numpy(dtype=np.int64)
        model = build_pipeline(
            recipe["model"],
            recipe["parameters"],
            recipe["columns"],
            recipe["refit_seed"],
            len(recipe["classes"]),
        )
        if recipe["method"] == "sigmoid":
            splits = calibration_splits(
                labels,
                development.metadata["duplicate_group"].to_numpy(str),
                recipe["inner_folds"],
                recipe["inner_seed"],
            )
            model = build_calibrator(model, splits)
        elif recipe["method"] != "raw":
            raise ValueError("Unknown frozen calibration method")
        model.fit(development.features, labels)
        if list(model.classes_) != recipe["classes"]:
            raise ValueError("Fitted class order differs from frozen recipe")
        path = local / f"{dataset}_{stratum}.joblib"
        joblib.dump(model, path)
        reloaded = joblib.load(path)
        probe = development.features.iloc[:1]
        np.testing.assert_allclose(
            model.predict_proba(probe),
            reloaded.predict_proba(probe),
            atol=0,
            rtol=0,
        )
        for _ in range(5):
            reloaded.predict_proba(probe)
        elapsed = []
        for _ in range(50):
            start = perf_counter()
            reloaded.predict_proba(probe)
            elapsed.append(1000 * (perf_counter() - start))
        timing.append(
            {
                "dataset": dataset,
                "stratum": stratum,
                "bytes": path.stat().st_size,
                "median_ms": float(np.median(elapsed)),
                "p95_ms": float(np.quantile(elapsed, 0.95)),
            }
        )
        schema = path.with_suffix(".json")
        _write_json(
            schema,
            {
                "recipe": recipe,
                "training_rows": len(labels),
                "input_plan_sha256": inputs[
                    "configs/final_evaluation_v1.json"
                ],
            },
        )
        artifacts.extend([path, schema])
        models[dataset, stratum] = reloaded
    # All models are frozen and reload-checked before held-out prediction.
    results, intervals, reliability = [], [], []
    predictions = root / "results/predictions/final_v1"
    predictions.mkdir(parents=True, exist_ok=True)
    for dataset in sorted({r["dataset"] for r in plan["recipes"]}):
        load_development(dataset, root)  # Reverify prepared byte checksums.
        metadata = pd.read_csv(
            root / f"data/splits/v1/{dataset}.csv",
            dtype={"record_id": str, "duplicate_group": str},
        )
        features = pd.read_csv(
            root / f"data/processed/v1/{dataset}_features.csv"
        )
        selected = metadata["partition"].eq("test")
        held = metadata.loc[selected].reset_index(drop=True)
        features = features.loc[selected].reset_index(drop=True)
        classes = next(
            r["classes"] for r in plan["recipes"] if r["dataset"] == dataset
        )
        truth = held["target"].to_numpy(dtype=np.int64)
        probabilities = {}
        for stratum in ("full", "reduced"):
            p = np.asarray(
                models[dataset, stratum].predict_proba(features),
                dtype=np.float64,
            )
            probabilities[stratum] = p
            results.append(
                {
                    "dataset": dataset,
                    "stratum": stratum,
                    **_metrics(truth, p, classes),
                }
            )
            table = reliability_table(truth == classes[-1], p[:, -1], 10)
            reliability.append(table.assign(dataset=dataset, stratum=stratum))
            private = held.copy()
            for i, label in enumerate(classes):
                private[f"probability_{label}"] = p[:, i]
            path = predictions / f"{dataset}_{stratum}.csv"
            private.to_csv(path, index=False)
            artifacts.append(path)
        draws, bounds = paired_intervals(
            truth,
            held["duplicate_group"].to_numpy(str),
            probabilities,
            classes,
            plan["paired_bootstrap_groups"],
            plan["bootstrap_seed"],
        )
        path = destination / f"{dataset}_bootstrap.csv"
        draws.to_csv(path, index=False)
        artifacts.append(path)
        intervals.append(bounds.assign(dataset=dataset))
    _write_json(destination / "metrics.json", results)
    pd.concat(intervals).to_csv(destination / "intervals.csv", index=False)
    pd.concat(reliability).to_csv(destination / "reliability.csv", index=False)
    pd.DataFrame(timing).to_csv(destination / "resources.csv", index=False)
    artifacts.extend(
        destination / name
        for name in (
            "metrics.json",
            "intervals.csv",
            "reliability.csv",
            "resources.csv",
        )
    )
    completed = {
        "status": "complete",
        "test_evaluated": True,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            )
        },
        "inputs": inputs,
        "outputs": {
            str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in artifacts
        },
    }
    _write_json(destination / "metadata.json", completed)
    return verify_final_outputs(root)
