"""Run nested development calibration and freeze later evaluation recipes."""

import hashlib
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

from maternal_risk.calibration import (
    build_calibrator,
    calibration_splits,
    probability_diagnostics,
    rank_candidates,
    reliability_table,
)
from maternal_risk.data import ROOT
from maternal_risk.evaluation import classification_metrics
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.provenance import text_sha256

LOGGER = logging.getLogger(__name__)
REVIEW_METRICS = [
    "macro_f1",
    "high_risk_recall",
    "severe_under_triage",
    "log_loss",
    "brier_multiclass",
    "brier_high",
    "pipeline_bytes",
    "latency_median_ms",
    "latency_p95_ms",
]


def verify_review_inputs(root: Path = ROOT) -> None:
    """Verify Phase 4 provenance before consuming its selection evidence.

    Args:
        root: Repository containing the completed resource experiment.

    Raises:
        ValueError: If prior input, code, or output fingerprints differ.
    """
    metadata = json.loads(
        (root / "results/resources/run_metadata.json").read_bytes()
    )
    hashes = dict(metadata["input_and_code_sha256"])
    hashes.update(
        {
            f"results/resources/{key}": value
            for key, value in metadata["output_sha256"].items()
        }
    )
    for name, expected in hashes.items():
        if text_sha256(root / name) != expected:
            raise ValueError(f"Phase 4 fingerprint differs: {name}")


def _subgroup_rows(
    features: pd.DataFrame,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    classes: list[int],
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    """Describe OOF errors with denominators and small-cell suppression."""
    age = features["age"]
    conditions = {
        "age_under_20": age.lt(20),
        "age_20_34": age.ge(20) & age.lt(35),
        "age_35_plus": age.ge(35),
        "age_unknown": age.isna(),
        "no_native_missing": features.notna().all(axis=1),
        "any_native_missing": features.isna().any(axis=1),
    }
    rows = []
    for name, mask in conditions.items():
        selected = mask.to_numpy()
        n = int(selected.sum())
        high = int((labels[selected] == classes[-1]).sum())
        row: dict[str, Any] = {"subgroup": name, "n": n, "n_high": high}
        row["errors"] = int((labels[selected] != predictions[selected]).sum())
        row["high_to_low_count"] = int(
            (
                (labels[selected] == classes[-1])
                & (predictions[selected] == classes[0])
            ).sum()
        )
        row["rates_suppressed"] = n < settings["minimum_subgroup_n"]
        row["high_rates_suppressed"] = (
            row["rates_suppressed"] or high < settings["minimum_high_n"]
        )
        row.update(
            {
                "macro_f1": None,
                "high_risk_recall": None,
                "severe_under_triage": None,
            }
        )
        if n:
            scores = classification_metrics(
                labels[selected],
                predictions[selected],
                probabilities[selected],
                classes,
            )
            if not row["rates_suppressed"]:
                row["macro_f1"] = scores["macro_f1"]
            if not row["high_rates_suppressed"]:
                for key in ["high_risk_recall", "severe_under_triage"]:
                    row[key] = scores[key]
        rows.append(row)
    return rows


def run_review_calibration(root: Path = ROOT) -> pd.DataFrame:
    """Evaluate raw and nested sigmoid candidates on development folds only.

    Args:
        root: Repository containing verified Phase 4 results and frozen data.

    Returns:
        Fold-mean/sample-SD table, also saved with pooled diagnostics, local
        OOFs, inner manifests, model checksums, and evaluation recipes.
        Heterogeneous dictionaries are JSON/estimator configuration boundaries.

    Raises:
        ValueError: If provenance, shortlist, classes, or coverage fail.
        ConvergenceWarning: If Logistic Regression fails to converge.
    """
    verify_review_inputs(root)
    settings = json.loads((root / "configs/review_v1.json").read_bytes())
    baseline = json.loads((root / "configs/baselines_v1.json").read_bytes())
    protocol = json.loads((root / "configs/protocol_v1.json").read_bytes())
    prior = pd.read_csv(root / "results/resources/summary.csv")
    output = root / "results/review"
    local_dir = root / "results/predictions/review_v1"
    model_dir = root / "models/review_v1"
    for path in [output, local_dir, model_dir]:
        path.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    reliability: list[pd.DataFrame] = []
    subgroups: list[dict[str, Any]] = []
    model_hashes: dict[str, str] = {}
    oof_hashes: dict[str, str] = {}
    shortlist_rows: list[pd.DataFrame] = []
    for dataset, candidates in settings["candidates"].items():
        data = load_development(dataset, root)
        y = data.metadata["target"].to_numpy(dtype=np.int64)
        folds = data.metadata["cv_fold"].to_numpy()
        duplicate_groups = data.metadata["duplicate_group"].to_numpy(dtype=str)
        dummy = float(
            prior.loc[
                prior["dataset"].eq(dataset)
                & prior["model"].eq("dummy")
                & prior["family"].eq("tier"),
                "macro_f1_mean",
            ].iloc[0]
        )
        for stratum, spec in candidates.items():
            eligible = prior.loc[
                prior["dataset"].eq(dataset)
                & prior["family"].eq("tier")
                & prior["model"].ne("dummy")
            ].copy()
            full = list(protocol["datasets"][dataset]["tiers"])[-1]
            eligible = eligible.loc[
                eligible["scenario"].eq(full)
                if stratum == "full"
                else eligible["scenario"].ne(full)
            ]
            eligible["candidate"] = (
                eligible["scenario"] + "/" + eligible["model"]
            )
            ranked = rank_candidates(
                eligible, dummy, settings["eligibility_margin"]
            )
            shortlist_rows.append(ranked.assign(stratum=stratum))
            if (
                ranked.empty
                or ranked.iloc[0]["candidate"]
                != f"{spec['tier']}/{spec['model']}"
            ):
                raise ValueError(
                    "Frozen shortlist differs from the Phase 4 rule"
                )
            columns = protocol["datasets"][dataset]["tiers"][spec["tier"]]
            x = data.features[columns]
            for method in settings["methods"]:
                candidate = f"{spec['tier']}_{spec['model']}_{method}"
                oof = np.full((len(x), len(data.classes)), np.nan)
                predicted = np.full(len(x), -1, dtype=np.int64)
                covered = np.zeros(len(x), dtype=int)
                for fold in sorted(np.unique(folds)):
                    train = np.flatnonzero(folds != fold)
                    valid = np.flatnonzero(folds == fold)
                    if set(duplicate_groups[train]) & set(
                        duplicate_groups[valid]
                    ):
                        raise ValueError("Outer duplicate groups overlap")
                    base = build_pipeline(
                        spec["model"],
                        baseline["models"][spec["model"]],
                        columns,
                        settings["seed"] + int(fold),
                        len(data.classes),
                    )
                    estimator: Any = base
                    if method == "sigmoid":
                        splits = calibration_splits(
                            y[train],
                            duplicate_groups[train],
                            settings["inner_folds"],
                            settings["seed"] + 100 + int(fold),
                        )
                        estimator = build_calibrator(base, splits)
                        manifest = data.metadata.iloc[train].copy()
                        assignment = np.full(len(train), -1)
                        for inner, (_, calibration) in enumerate(splits):
                            assignment[calibration] = inner
                        manifest["inner_calibration_fold"] = assignment
                        manifest.to_csv(
                            local_dir
                            / f"{dataset}_{stratum}_{fold}_inner.csv",
                            index=False,
                        )
                    start = time.perf_counter()
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", ConvergenceWarning)
                        estimator.fit(x.iloc[train], y[train])
                    fit_seconds = time.perf_counter() - start
                    if list(estimator.classes_) != data.classes:
                        raise ValueError(
                            "Estimator classes differ from protocol"
                        )
                    p = np.asarray(
                        estimator.predict_proba(x.iloc[valid]), dtype=float
                    )
                    prediction = np.asarray(
                        estimator.predict(x.iloc[valid]), dtype=np.int64
                    )
                    oof[valid] = p
                    predicted[valid] = prediction
                    covered[valid] += 1
                    metrics = classification_metrics(
                        y[valid], prediction, p, data.classes
                    )
                    metrics.update(
                        probability_diagnostics(y[valid], p, data.classes)
                    )
                    details[f"{dataset}/{candidate}/{fold}"] = metrics
                    model_path = (
                        model_dir / f"{dataset}_{candidate}_{fold}.joblib"
                    )
                    joblib.dump(estimator, model_path)
                    restored = joblib.load(model_path)
                    sample = x.iloc[valid[:1]]
                    np.testing.assert_allclose(
                        restored.predict_proba(sample),
                        p[:1],
                        atol=1e-12,
                        rtol=1e-12,
                    )
                    model_hashes[model_path.relative_to(root).as_posix()] = (
                        hashlib.sha256(model_path.read_bytes()).hexdigest()
                    )
                    for _ in range(settings["latency_warmup"]):
                        estimator.predict_proba(sample)
                    times = []
                    for _ in range(settings["latency_repeats"]):
                        start = time.perf_counter()
                        estimator.predict_proba(sample)
                        times.append((time.perf_counter() - start) * 1000)
                    rows.append(
                        {
                            "dataset": dataset,
                            "stratum": stratum,
                            "tier": spec["tier"],
                            "model": spec["model"],
                            "method": method,
                            "candidate": candidate,
                            "fold": int(fold),
                            "train_n": len(train),
                            "validation_n": len(valid),
                            "fit_seconds": fit_seconds,
                            "pipeline_bytes": model_path.stat().st_size,
                            "latency_median_ms": float(np.median(times)),
                            "latency_p95_ms": float(np.percentile(times, 95)),
                            **{
                                k: metrics[k]
                                for k in REVIEW_METRICS
                                if k in metrics
                            },
                        }
                    )
                    LOGGER.info(
                        "Calibrated review: %s %s fold %s",
                        dataset,
                        candidate,
                        fold,
                    )
                if not np.all(covered == 1) or not np.isfinite(oof).all():
                    raise ValueError("Review OOF coverage is incomplete")
                pooled = classification_metrics(
                    y, predicted, oof, data.classes
                )
                pooled.update(probability_diagnostics(y, oof, data.classes))
                details[f"{dataset}/{candidate}/pooled_oof"] = pooled
                table = reliability_table(
                    y == data.classes[-1],
                    oof[:, -1],
                    settings["reliability_bins"],
                )
                reliability.append(
                    table.assign(
                        dataset=dataset,
                        stratum=stratum,
                        candidate=candidate,
                        method=method,
                    )
                )
                subgroups.extend(
                    {
                        "dataset": dataset,
                        "stratum": stratum,
                        "candidate": candidate,
                        **r,
                    }
                    for r in _subgroup_rows(
                        x, y, predicted, oof, data.classes, settings
                    )
                )
                local = data.metadata.copy()
                local["prediction"] = predicted
                for index, label in enumerate(data.classes):
                    local[f"probability_{label}"] = oof[:, index]
                path = local_dir / f"{dataset}_{candidate}.csv"
                local.to_csv(path, index=False)
                oof_hashes[path.relative_to(root).as_posix()] = hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                if method == "raw":
                    previous = pd.read_csv(
                        root
                        / f"results/predictions/resources_v1/{dataset}"
                        / f"{spec['tier']}_{spec['model']}.csv",
                        dtype={"record_id": str, "duplicate_group": str},
                    )
                    pd.testing.assert_frame_equal(
                        local,
                        previous,
                        check_exact=False,
                        atol=1e-12,
                        rtol=1e-12,
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "calibration_folds.csv", index=False)
    keys = ["dataset", "stratum", "tier", "model", "method", "candidate"]
    summary = frame.groupby(keys)[REVIEW_METRICS].agg(["mean", "std"])
    summary.columns = [
        "_".join(p)
        for p in cast(pd.MultiIndex, summary.columns).to_flat_index()
    ]
    summary = summary.reset_index()
    summary.to_csv(output / "calibration_summary.csv", index=False)
    pd.concat(reliability).to_csv(output / "reliability.csv", index=False)
    pd.DataFrame(subgroups).to_csv(output / "subgroups.csv", index=False)
    pd.concat(shortlist_rows).to_csv(
        output / "shortlist_ranking.csv", index=False
    )
    (output / "metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    selection: dict[str, Any] = {
        "version": "review_v1",
        "test_evaluated": False,
        "recipes": [],
    }
    rankings = []
    for (dataset_key, stratum_key), group in summary.groupby(
        ["dataset", "stratum"]
    ):
        dataset, stratum = str(dataset_key), str(stratum_key)
        dummy = float(
            prior.loc[
                prior["dataset"].eq(dataset) & prior["model"].eq("dummy"),
                "macro_f1_mean",
            ].iloc[0]
        )
        ranked = rank_candidates(group, dummy, settings["eligibility_margin"])
        rankings.append(ranked.assign(rank=range(1, len(ranked) + 1)))
        if ranked.empty:
            continue
        winner = ranked.iloc[0]
        selection["recipes"].append(
            {
                "dataset": dataset,
                "stratum": stratum,
                "candidate": winner["candidate"],
                "tier": winner["tier"],
                "model": winner["model"],
                "method": winner["method"],
                "columns": protocol["datasets"][dataset]["tiers"][
                    winner["tier"]
                ],
                "classes": sorted(
                    protocol["datasets"][dataset]["labels"].values()
                ),
                "parameters": baseline["models"][winner["model"]],
                "refit_seed": settings["seed"],
                "inner_seed": settings["seed"] + 100,
                "inner_folds": settings["inner_folds"],
            }
        )
    pd.concat(rankings).to_csv(output / "selection_ranking.csv", index=False)
    selection["prediction_policy"] = "argmax; no abstention"
    selection["paired_bootstrap_groups"] = 1000
    selection["bootstrap_seed"] = settings["seed"]
    selection["comparison"] = (
        "selected full versus selected reduced within dataset"
    )
    (output / "selected_recipes.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    sources = [
        "configs/review_v1.json",
        "configs/baselines_v1.json",
        "configs/protocol_v1.json",
        "docs/REVIEW_METHODS.md",
        "results/resources/run_metadata.json",
        "results/resources/summary.csv",
        "results/protocol/v1_summary.json",
        *[
            f"src/maternal_risk/{name}.py"
            for name in [
                "review_training",
                "calibration",
                "modeling",
                "evaluation",
                "provenance",
            ]
        ],
    ]
    metadata = {
        "test_predictions_generated": False,
        "outer_candidate_fits": len(frame),
        "base_estimator_fits": sum(
            1 if row["method"] == "raw" else settings["inner_folds"] + 1
            for row in rows
        ),
        "input_and_code_sha256": {
            name: text_sha256(root / name) for name in sources
        },
        "output_sha256": {
            p.name: text_sha256(p)
            for p in output.iterdir()
            if p.name
            in [
                "calibration_folds.csv",
                "calibration_summary.csv",
                "reliability.csv",
                "subgroups.csv",
                "shortlist_ranking.csv",
                "metrics.json",
                "selection_ranking.csv",
                "selected_recipes.json",
            ]
        },
        "model_sha256": model_hashes,
        "oof_sha256": oof_hashes,
        "inner_split_sha256": {
            p.relative_to(root).as_posix(): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in local_dir.glob("*_inner.csv")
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
        "text_hash_policy": (
            "SHA-256 after CRLF-to-LF normalization; "
            "binary/local artifacts byte-exact"
        ),
    }
    (output / "calibration_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return summary
