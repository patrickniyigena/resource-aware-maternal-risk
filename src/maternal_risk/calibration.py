"""Grouped calibration, probability diagnostics, and candidate ranking."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline


def calibration_splits(
    labels: NDArray[np.int64], groups: NDArray[np.str_], count: int, seed: int
) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Create inner splits relative to one outer training partition.

    Args:
        labels: Outer-training labels, excluding outer validation and test.
        groups: Duplicate groups in the same row order.
        count: Number of inner folds.
        seed: Prespecified inner split seed.

    Returns:
        Training/calibration index pairs with each row calibrated once.

    Raises:
        ValueError: If shapes, class coverage, or group isolation fail.
    """
    if labels.ndim != 1 or labels.shape != groups.shape or count < 2:
        raise ValueError(
            "Inner labels/groups must align with at least two folds"
        )
    classes = set(labels)
    if len(classes) < 2:
        raise ValueError("Calibration requires at least two classes")
    splitter = StratifiedGroupKFold(
        n_splits=count, shuffle=True, random_state=seed
    )
    splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    coverage = np.zeros(len(labels), dtype=int)
    for train, valid in splits:
        if set(groups[train]) & set(groups[valid]):
            raise ValueError("Duplicate groups cross calibration boundaries")
        if set(labels[train]) != classes or set(labels[valid]) != classes:
            raise ValueError("Every inner partition must contain every class")
        coverage[valid] += 1
    if not np.all(coverage == 1):
        raise ValueError("Inner calibration rows must be covered once")
    return splits


def build_calibrator(
    pipeline: Pipeline,
    splits: list[tuple[NDArray[np.int64], NDArray[np.int64]]],
) -> CalibratedClassifierCV:
    """Wrap an unfitted full pipeline with nested sigmoid calibration.

    Args:
        pipeline: Unfitted selector/imputer/scaler/estimator pipeline.
        splits: Explicit grouped indices relative to data passed to fit.

    Returns:
        Unfitted calibrator. Inner OOF scores train the sigmoid; the base
        pipeline is then fitted on all outer-training rows. Validation
        records never enter either fit. Multiclass scores are normalized
        by scikit-learn after one-versus-rest sigmoid calibration.
    """
    return CalibratedClassifierCV(
        estimator=pipeline,
        method="sigmoid",
        cv=splits,
        ensemble=False,
        n_jobs=1,
    )


def probability_diagnostics(
    labels: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    classes: list[int],
) -> dict[str, float]:
    """Compute explicitly defined Brier scores for aligned probabilities.

    Args:
        labels: True validation labels.
        probabilities: Row-by-class probabilities in declared class order.
        classes: Ordered low-to-high class labels.

    Returns:
        Multiclass sum-of-squared-errors Brier score (range 0 to 2) and
        binary high-versus-rest Brier score (range 0 to 1).

    Raises:
        ValueError: If labels or probabilities are invalid.
    """
    p = np.asarray(probabilities, dtype=float)
    if (
        not classes
        or len(set(classes)) != len(classes)
        or labels.size == 0
        or p.shape != (len(labels), len(classes))
        or not np.isin(labels, classes).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Labels and probability columns must be valid and aligned"
        )
    p = p / p.sum(axis=1, keepdims=True)
    indicator = labels[:, None] == np.asarray(classes)[None, :]
    return {
        "brier_multiclass": float(
            np.mean(np.sum((p - indicator) ** 2, axis=1))
        ),
        "brier_high": float(np.mean((p[:, -1] - indicator[:, -1]) ** 2)),
    }


def reliability_table(
    truth_high: NDArray[np.bool_],
    probability_high: NDArray[np.float64],
    bins: int,
) -> pd.DataFrame:
    """Bin high-risk probabilities with empty bins retained explicitly.

    Args:
        truth_high: Boolean high-versus-rest outcomes for validation rows.
        probability_high: Corresponding predicted high-risk probabilities.
        bins: Number of equal-width intervals over zero to one.

    Returns:
        Bin boundaries, support, event count, mean prediction, and observed
        high-risk fraction. Empty-bin means are NaN. One belongs to last bin.

    Raises:
        ValueError: If input arrays or bin count are invalid.
    """
    if (
        bins < 1
        or truth_high.shape != probability_high.shape
        or truth_high.ndim != 1
        or not np.isfinite(probability_high).all()
        or (probability_high < 0).any()
        or (probability_high > 1).any()
    ):
        raise ValueError("Reliability inputs must align and lie in [0, 1]")
    indices = np.minimum((probability_high * bins).astype(int), bins - 1)
    rows = []
    for index in range(bins):
        selected = indices == index
        n = int(selected.sum())
        events = int(truth_high[selected].sum())
        rows.append(
            {
                "bin": index,
                "lower": index / bins,
                "upper": (index + 1) / bins,
                "n": n,
                "n_high": events,
                "mean_probability": float(probability_high[selected].mean())
                if n
                else np.nan,
                "observed_high_fraction": events / n if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def rank_candidates(
    summary: pd.DataFrame, dummy_f1: float, margin: float
) -> pd.DataFrame:
    """Rank eligible configurations under the frozen safety-oriented rule.

    Args:
        summary: Candidate rows for one dataset/availability stratum.
        dummy_f1: Mean development macro-F1 of the majority baseline.
        margin: Prespecified required improvement over the majority baseline.

    Returns:
        Eligible rows in selection order; an empty table means no selection.
        Values are retained at original precision; rounded copies break ties.

    Raises:
        ValueError: If the margin or required ranking values are invalid.
    """
    metrics = [
        "high_risk_recall_mean",
        "severe_under_triage_mean",
        "macro_f1_mean",
    ]
    if (
        margin < 0
        or not np.isfinite(
            summary[[*metrics, "pipeline_bytes_mean"]].to_numpy()
        ).all()
    ):
        raise ValueError(
            "Ranking metrics must be finite and margin nonnegative"
        )
    eligible = summary.loc[
        summary["macro_f1_mean"].ge(dummy_f1 + margin)
    ].copy()
    for column in metrics:
        eligible[f"rank_{column}"] = eligible[column].round(6)
    result = eligible.sort_values(
        [*[f"rank_{m}" for m in metrics], "pipeline_bytes_mean", "candidate"],
        ascending=[False, True, False, True, True],
    )
    return result.drop(columns=[f"rank_{m}" for m in metrics])
