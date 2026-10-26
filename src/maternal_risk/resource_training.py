"""Run paired availability experiments on frozen development folds."""

import importlib.metadata
import io
import json
import logging
import platform
import time
import warnings
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from maternal_risk.data import ROOT
from maternal_risk.evaluation import classification_metrics
from maternal_risk.modeling import (
    DevelopmentData,
    build_pipeline,
    load_development,
)
from maternal_risk.provenance import text_sha256
from maternal_risk.resources import (
    Scenario,
    mask_measurements,
    restore_source_pressures,
    select_shortlist,
    structural_scenarios,
)
from maternal_risk.training import SCALARS

LOGGER = logging.getLogger(__name__)
MEASURES = [*SCALARS, "pipeline_bytes", "latency_median_ms", "latency_p95_ms"]


def summarize_folds(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Aggregate paired fold metrics, with sample standard deviations.

    Args:
        frame: One row per fold and condition; seeds must be collapsed first
            when summarizing a multi-seed missingness condition.
        keys: Condition identifiers to retain as columns.

    Returns:
        Mean and sample standard deviation for each measurement.
    """
    summary = frame.groupby(keys, dropna=False)[MEASURES].agg(["mean", "std"])
    summary.columns = [
        "_".join(parts)
        for parts in cast(pd.MultiIndex, summary.columns).to_flat_index()
    ]
    return summary.reset_index()


def _evaluate_scenario(
    data: DevelopmentData,
    dataset: str,
    scenario: Scenario,
    model: str,
    parameters: dict[str, Any],
    settings: dict[str, Any],
    groups: dict[str, list[str]],
    source_features: pd.DataFrame,
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit independent fold pipelines and save local OOF evidence.

    Any annotations describe heterogeneous estimator/config and JSON metric
    boundaries. Tabular feature schemas and scenario fields remain explicit.
    """
    x = source_features
    masked = (
        mask_measurements(x, groups, scenario.rate, scenario.mask_seed)
        if scenario.family == "missingness"
        else x
    )
    training = masked if scenario.mode == "train_and_validation" else x
    y = data.metadata["target"].to_numpy(dtype=np.int64)
    folds = data.metadata["cv_fold"].to_numpy()
    probabilities = np.full((len(x), len(data.classes)), np.nan)
    predictions = np.full(len(x), -1, dtype=np.int64)
    coverage = np.zeros(len(x), dtype=int)
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for fold in sorted(np.unique(folds)):
        train = np.flatnonzero(folds != fold)
        valid = np.flatnonzero(folds == fold)
        pipeline = build_pipeline(
            model,
            parameters,
            list(scenario.columns),
            settings["seed"] + int(fold),
            len(data.classes),
        )
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            pipeline.fit(training.iloc[train], y[train])
        fit_seconds = time.perf_counter() - start
        if list(pipeline.classes_) != data.classes:
            raise ValueError("Probability classes differ from frozen labels")
        probability = pipeline.predict_proba(masked.iloc[valid])
        predicted = pipeline.predict(masked.iloc[valid]).astype(np.int64)
        probabilities[valid] = probability
        predictions[valid] = predicted
        coverage[valid] += 1
        metrics = classification_metrics(
            y[valid], predicted, probability, data.classes
        )
        details[str(fold)] = metrics
        # Measure the complete pipeline without retaining hundreds of models.
        buffer = io.BytesIO()
        joblib.dump(pipeline, buffer)
        size = buffer.tell()
        buffer.seek(0)
        restored = joblib.load(buffer)
        sample = masked.iloc[valid[:1]]
        np.testing.assert_allclose(
            restored.predict_proba(sample), probability[:1]
        )
        for _ in range(settings["latency_warmup"]):
            pipeline.predict_proba(sample)
        timings = []
        for _ in range(settings["latency_repeats"]):
            start = time.perf_counter()
            pipeline.predict_proba(sample)
            timings.append((time.perf_counter() - start) * 1000)
        observed = x.iloc[valid].notna()
        newly_missing = observed & masked.iloc[valid].isna()
        rows.append(
            {
                "dataset": dataset,
                "scenario": scenario.name,
                "family": scenario.family,
                "model": model,
                "mode": scenario.mode,
                "rate": scenario.rate,
                "mask_seed": scenario.mask_seed,
                "fold": int(fold),
                "feature_count": len(scenario.columns),
                "train_n": len(train),
                "validation_n": len(valid),
                "fit_seconds": fit_seconds,
                "pipeline_bytes": size,
                "latency_median_ms": float(np.median(timings)),
                "latency_p95_ms": float(np.percentile(timings, 95)),
                "observed_validation_cells": int(observed.to_numpy().sum()),
                "newly_masked_validation_cells": int(
                    newly_missing.to_numpy().sum()
                ),
                "newly_masked_training_cells": int(
                    (x.iloc[train].notna() & training.iloc[train].isna())
                    .to_numpy()
                    .sum()
                ),
                **{key: metrics[key] for key in SCALARS},
            }
        )
    if not np.all(coverage == 1) or not np.isfinite(probabilities).all():
        raise ValueError("OOF evidence must cover development exactly once")
    details["pooled_oof"] = classification_metrics(
        y, predictions, probabilities, data.classes
    )
    local = data.metadata.copy()
    local["prediction"] = predictions
    for index, label in enumerate(data.classes):
        local[f"probability_{label}"] = probabilities[:, index]
    path = (
        root
        / f"results/predictions/resources_v1/{dataset}"
        / f"{scenario.name}_{model}.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    local.to_csv(path, index=False)
    LOGGER.info("Completed %s / %s / %s", dataset, scenario.name, model)
    return rows, details


def run_resources(root: Path = ROOT) -> pd.DataFrame:
    """Execute configured Phase 4 experiments without accessing test labels.

    Args:
        root: Repository with verified prepared data and Phase 3 aggregates.

    Returns:
        Scenario summary. Saves aggregate metrics, paired deltas, mask audit,
        and provenance; row-level OOF predictions remain Git-ignored.

    Raises:
        ValueError: If baseline provenance, data alignment, or coverage fails.
        ConvergenceWarning: If a fitted Logistic Regression fails to converge.
    """
    config = json.loads((root / "configs/resources_v1.json").read_bytes())
    baseline = json.loads((root / "configs/baselines_v1.json").read_bytes())
    protocol = json.loads((root / "configs/protocol_v1.json").read_bytes())
    old_metadata = json.loads(
        (root / "results/baselines/run_metadata.json").read_bytes()
    )
    for name, expected in old_metadata["input_and_code_sha256"].items():
        if text_sha256(root / name) != expected:
            raise ValueError(f"Baseline provenance differs: {name}")
    baseline_summary = pd.read_csv(root / "results/baselines/summary.csv")
    output = root / "results/resources"
    output.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    shortlists: dict[str, list[str]] = {}
    definitions: dict[str, Any] = {}
    for dataset, task in protocol["datasets"].items():
        data = load_development(dataset, root)
        groups = config["groups"][dataset]
        structural = structural_scenarios(task["tiers"], groups)
        shortlist = select_shortlist(
            baseline_summary.loc[baseline_summary["dataset"].eq(dataset)],
            config["eligibility_margin"],
            config["shortlist_size"],
        )
        shortlists[dataset] = shortlist
        columns = tuple(data.features.columns)
        intermittent = [Scenario("missing_reference", "missingness", columns)]
        intermittent.extend(
            Scenario(
                f"missing_{mode}_{int(rate * 100)}_seed{seed}",
                "missingness",
                columns,
                mode,
                rate,
                seed,
            )
            for mode in config["modes"]
            for rate in config["rates"]
            if rate > 0
            for seed in config["mask_seeds"]
        )
        sensitivity = restore_source_pressures(dataset, data, root)
        for scenario in [*structural, *intermittent]:
            definitions[f"{dataset}/{scenario.name}"] = {
                "family": scenario.family,
                "columns": list(scenario.columns),
                "mode": scenario.mode,
                "rate": scenario.rate,
                "mask_seed": scenario.mask_seed,
            }
            models = (
                shortlist
                if scenario.family == "missingness"
                else list(baseline["models"])
            )
            for model in models:
                rows, scores = _evaluate_scenario(
                    data,
                    dataset,
                    scenario,
                    model,
                    baseline["models"][model],
                    config,
                    groups,
                    sensitivity
                    if scenario.family == "sensitivity"
                    else data.features,
                    root,
                )
                all_rows.extend(rows)
                details[f"{dataset}/{scenario.name}/{model}"] = scores
        # Partial fold table is useful after interruption; metadata is written
        # only on completion; consumers verify output hashes.
        pd.DataFrame(all_rows).to_csv(output / "fold_metrics.csv", index=False)
    frame = pd.DataFrame(all_rows)
    keys = [
        "dataset",
        "scenario",
        "family",
        "model",
        "mode",
        "rate",
        "mask_seed",
        "feature_count",
    ]
    summary = summarize_folds(frame, keys)
    summary.to_csv(output / "summary.csv", index=False)
    missing = frame.loc[frame["family"].eq("missingness")]
    # Seed replicates share validation records; average within each fold first.
    collapsed = (
        missing.groupby(["dataset", "model", "mode", "rate", "fold"])[MEASURES]
        .mean()
        .reset_index()
    )
    summarize_folds(collapsed, ["dataset", "model", "mode", "rate"]).to_csv(
        output / "missingness_summary.csv", index=False
    )
    paired: list[pd.DataFrame] = []
    for dataset, task in protocol["datasets"].items():
        selected = frame.loc[frame["dataset"].eq(dataset)]
        reference = selected.loc[
            selected["scenario"].eq(list(task["tiers"])[-1])
        ]
        merged = selected.merge(
            reference[["model", "fold", *SCALARS]],
            on=["model", "fold"],
            suffixes=("", "_full"),
            validate="many_to_one",
        )
        for metric in SCALARS:
            merged[f"delta_{metric}"] = (
                merged[metric] - merged[f"{metric}_full"]
            )
        paired.append(
            merged[[*keys, "fold", *[f"delta_{m}" for m in SCALARS]]]
        )
    pd.concat(paired).to_csv(output / "paired_deltas.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    sources = [
        "configs/resources_v1.json",
        "docs/RESOURCE_METHODS.md",
        "configs/baselines_v1.json",
        "configs/protocol_v1.json",
        "results/protocol/v1_summary.json",
        "results/baselines/summary.csv",
        "results/baselines/run_metadata.json",
        *[
            f"src/maternal_risk/{name}.py"
            for name in [
                "resources",
                "resource_training",
                "modeling",
                "evaluation",
                "provenance",
                "training",
                "data",
            ]
        ],
    ]
    metadata = {
        "scope": "development_cv_only",
        "test_predictions_generated": False,
        "config": config,
        "shortlists": shortlists,
        "scenarios": definitions,
        "fold_fits": len(frame),
        "text_hash_policy": "SHA-256 after CRLF-to-LF normalization",
        "input_and_code_sha256": {
            name: text_sha256(root / name) for name in sources
        },
        "output_sha256": {
            path.name: text_sha256(path)
            for path in output.iterdir()
            if path.suffix in {".json", ".csv"}
            and path.name != "run_metadata.json"
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            ]
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "latency_method": (
            "Single-row pipeline.predict_proba including preprocessing; "
            "laptop wall-clock; not deployment timing"
        ),
        "uncertainty": (
            "Sample fold SD, not CI; missingness seeds averaged "
            "within fold before SD"
        ),
        "model_artifacts": (
            "Pipelines serialized in memory and reload-checked; "
            "regenerate from configuration; OOF predictions local only"
        ),
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return summary
