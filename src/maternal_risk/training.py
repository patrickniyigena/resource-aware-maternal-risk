"""Run prespecified full-feature baselines on development folds only."""

import importlib.metadata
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
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.provenance import text_sha256

LOGGER = logging.getLogger(__name__)
SCALARS = ["macro_f1", "high_risk_recall", "severe_under_triage", "log_loss"]


def run_baselines(root: Path = ROOT) -> pd.DataFrame:
    """Fit five model families on each of the five development folds.

    Args:
        root: Repository containing frozen protocol and model configurations.

    Returns:
        Aggregate mean/std comparison across folds. Writes aggregate JSON,
        CSV, and run provenance to results/baselines; fold models and OOF
        record-level predictions are saved only in Git-ignored directories.

    Raises:
        ValueError: If class alignment, validation coverage, or group
            isolation fails. Source/config checksum errors also fail early.
        ConvergenceWarning: If Logistic Regression does not converge.
    """
    config_path = root / "configs/baselines_v1.json"
    config = json.loads(config_path.read_bytes())
    protocol = json.loads((root / "configs/protocol_v1.json").read_bytes())
    output = root / "results/baselines"
    output.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    for dataset in protocol["datasets"]:
        data = load_development(dataset, root)
        x = data.features
        y = data.metadata["target"].to_numpy(dtype=np.int64)
        folds = data.metadata["cv_fold"].to_numpy()
        for model, parameters in config["models"].items():
            oof = np.full((len(x), len(data.classes)), np.nan)
            predicted = np.full(len(x), -1, dtype=np.int64)
            covered = np.zeros(len(x), dtype=int)
            for fold in sorted(np.unique(folds)):
                train = np.flatnonzero(folds != fold)
                valid = np.flatnonzero(folds == fold)
                groups = data.metadata["duplicate_group"]
                if set(groups.iloc[train]) & set(groups.iloc[valid]):
                    raise ValueError("Training and validation groups overlap")
                pipeline = build_pipeline(
                    model,
                    parameters,
                    list(x.columns),
                    config["seed"] + int(fold),
                    len(data.classes),
                )
                start = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    pipeline.fit(x.iloc[train], y[train])
                fit_seconds = time.perf_counter() - start
                if list(pipeline.classes_) != data.classes:
                    raise ValueError("Estimator probability classes differ")
                probabilities = pipeline.predict_proba(x.iloc[valid])
                predictions = pipeline.predict(x.iloc[valid]).astype(np.int64)
                oof[valid] = probabilities
                predicted[valid] = predictions
                covered[valid] += 1
                scores = classification_metrics(
                    y[valid], predictions, probabilities, data.classes
                )
                path = (
                    root
                    / f"models/baseline_v1/{dataset}_{model}_{fold}.joblib"
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(pipeline, path)
                restored = joblib.load(path)
                np.testing.assert_allclose(
                    restored.predict_proba(x.iloc[valid[:3]]),
                    probabilities[:3],
                )
                sample = x.iloc[valid[:1]]
                for _ in range(config["latency_warmup"]):
                    pipeline.predict_proba(sample)
                timings = []
                for _ in range(config["latency_repeats"]):
                    start = time.perf_counter()
                    pipeline.predict_proba(sample)
                    timings.append((time.perf_counter() - start) * 1000)
                row = {
                    "dataset": dataset,
                    "tier": data.tier,
                    "model": model,
                    "fold": int(fold),
                    "train_n": len(train),
                    "validation_n": len(valid),
                    "fit_seconds": fit_seconds,
                    "pipeline_bytes": path.stat().st_size,
                    "latency_median_ms": float(np.median(timings)),
                    "latency_p95_ms": float(np.percentile(timings, 95)),
                    **{k: scores[k] for k in SCALARS},
                }
                fold_rows.append(row)
                details[f"{dataset}/{model}/{fold}"] = scores
                LOGGER.info("Completed %s %s fold %s", dataset, model, fold)
            if not np.all(covered == 1) or not np.isfinite(oof).all():
                raise ValueError(
                    "OOF predictions do not cover development once"
                )
            details[f"{dataset}/{model}/pooled_oof"] = classification_metrics(
                y, predicted, oof, data.classes
            )
            local = data.metadata.copy()
            local["prediction"] = predicted
            for index, label in enumerate(data.classes):
                local[f"probability_{label}"] = oof[:, index]
            path = (
                root / f"results/predictions/baseline_v1/{dataset}_{model}.csv"
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            local.to_csv(path, index=False)
    folds_frame = pd.DataFrame(fold_rows)
    summary = folds_frame.groupby(["dataset", "tier", "model"])[
        [*SCALARS, "pipeline_bytes", "latency_median_ms"]
    ].agg(["mean", "std"])
    summary.columns = [
        "_".join(parts)
        for parts in cast(pd.MultiIndex, summary.columns).to_flat_index()
    ]
    summary = summary.reset_index()
    folds_frame.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    sources = [
        config_path,
        root / "configs/protocol_v1.json",
        root / "results/protocol/v1_summary.json",
        *[
            Path(__file__).with_name(name)
            for name in [
                "modeling.py",
                "evaluation.py",
                "training.py",
                "provenance.py",
            ]
        ],
    ]
    provenance = {
        "scope": config["scope"],
        "text_hash_policy": "SHA-256 after CRLF-to-LF normalization",
        "test_predictions_generated": False,
        "config": config,
        "input_and_code_sha256": {
            path.relative_to(root).as_posix(): text_sha256(path)
            for path in sources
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
            "Single-row pipeline.predict_proba, including preprocessing"
        ),
        "latency_limits": (
            "Wall-clock laptop benchmark; timings vary between runs"
        ),
    }
    (output / "run_metadata.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    return summary
