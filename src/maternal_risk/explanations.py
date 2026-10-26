"""Exact grouped Shapley values and held-out grouped permutation importance."""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from maternal_risk.evaluation import classification_metrics

ProbabilityFunction = Callable[[pd.DataFrame], NDArray[np.float64]]


@dataclass(frozen=True)
class GroupAttributions:
    """High-risk probability attributions for an empirical background."""

    values: pd.DataFrame
    base_value: float
    predictions: NDArray[np.float64]
    max_additivity_error: float


def _validate_groups(columns: list[str], groups: dict[str, list[str]]) -> None:
    """Require disjoint measurement groups covering the declared schema."""
    grouped = [name for names in groups.values() for name in names]
    if (
        not groups
        or any(not names for names in groups.values())
        or len(grouped) != len(set(grouped))
        or set(grouped) != set(columns)
    ):
        raise ValueError("Groups must partition the feature schema")


def exact_group_shapley(
    predict: ProbabilityFunction,
    samples: pd.DataFrame,
    background: pd.DataFrame,
    groups: dict[str, list[str]],
) -> GroupAttributions:
    """Enumerate all coalitions for grouped interventional SHAP attributions.

    Args:
        predict: Full pipeline probability function; last class is high risk.
        samples: Validation rows to explain, in canonical feature order.
        background: Training-only rows, never imputed using validation data.
        groups: Measurement groups; BP is one player with two raw columns.

    Returns:
        Shapley values on the high-risk probability scale. Coalition value
        averages predictions after replacing absent groups with each empirical
        background record. Exactness is relative to that empirical reference,
        not the population distribution. Native NaNs enter the full pipeline.
        This is a grouped Shapley game, not individual-feature TreeSHAP.

    Raises:
        ValueError: If schemas/groups are invalid or more than ten groups.
        AssertionError: If local additivity fails numerical verification.
    """
    _validate_groups(list(samples.columns), groups)
    if (
        list(background.columns) != list(samples.columns)
        or background.empty
        or samples.empty
        or len(groups) > 10
    ):
        raise ValueError(
            "Nonempty aligned inputs and at most ten groups required"
        )
    names = list(groups)
    count = len(names)
    coalitions = 1 << count
    base = float(np.asarray(predict(background), dtype=float)[:, -1].mean())
    predictions = np.asarray(predict(samples), dtype=float)[:, -1]
    attributions = np.zeros((len(samples), count))
    for row_index in range(len(samples)):
        blocks = []
        for mask in range(coalitions):
            block = background.copy()
            for player, name in enumerate(names):
                if mask & (1 << player):
                    for column in groups[name]:
                        block[column] = samples.iloc[row_index][column]
            blocks.append(block)
        combined = pd.concat(blocks, ignore_index=True)
        values = (
            np.asarray(predict(combined), dtype=float)[:, -1]
            .reshape(coalitions, len(background))
            .mean(axis=1)
        )
        for player in range(count):
            for mask in range(coalitions):
                if mask & (1 << player):
                    continue
                size = mask.bit_count()
                weight = 1 / (count * math.comb(count - 1, size))
                attributions[row_index, player] += weight * (
                    values[mask | (1 << player)] - values[mask]
                )
    reconstructed = base + attributions.sum(axis=1)
    np.testing.assert_allclose(reconstructed, predictions, atol=2e-6, rtol=0)
    return GroupAttributions(
        pd.DataFrame(attributions, columns=names, index=samples.index),
        base,
        predictions,
        float(np.max(np.abs(reconstructed - predictions))),
    )


def grouped_permutation(
    predict: ProbabilityFunction,
    features: pd.DataFrame,
    labels: NDArray[np.int64],
    classes: list[int],
    groups: dict[str, list[str]],
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    """Permute whole measurement groups within an outer validation fold.

    Args:
        predict: Fitted probability function, never refitted by this function.
        features: Validation-only raw feature rows.
        labels: Validation labels aligned with features.
        classes: Ordered probability class labels.
        groups: Disjoint measurement groups covering the raw feature schema.
        repeats: Number of independent row shuffles per group.
        seed: Prespecified random seed, shared across compared configurations.

    Returns:
        Repeat-level drop in macro-F1 and high-risk recall and increase in
        log loss and severe under-triage. BP columns share a permutation.
        Correlated predictors and off-distribution rows limit interpretation.

    Raises:
        ValueError: If groups are invalid or repeats is less than one.
    """
    _validate_groups(list(features.columns), groups)
    if repeats < 1:
        raise ValueError("At least one permutation repeat is required")
    p = predict(features)
    baseline = classification_metrics(
        labels, np.asarray(classes)[p.argmax(axis=1)], p, classes
    )
    rows = []
    for group, columns in groups.items():
        rng = np.random.default_rng(seed)
        for repeat in range(repeats):
            shuffled = features.copy()
            order = rng.permutation(len(features))
            shuffled.loc[:, columns] = features.iloc[order][columns].to_numpy()
            probability = predict(shuffled)
            scores = classification_metrics(
                labels,
                np.asarray(classes)[probability.argmax(axis=1)],
                probability,
                classes,
            )
            rows.append(
                {
                    "group": group,
                    "repeat": repeat,
                    "macro_f1_drop": baseline["macro_f1"] - scores["macro_f1"],
                    "high_risk_recall_drop": baseline["high_risk_recall"]
                    - scores["high_risk_recall"]
                    if baseline["n_high"]
                    else np.nan,
                    "severe_under_triage_increase": scores[
                        "severe_under_triage"
                    ]
                    - baseline["severe_under_triage"]
                    if baseline["n_high"]
                    else np.nan,
                    "log_loss_increase": scores["log_loss"]
                    - baseline["log_loss"],
                }
            )
    return pd.DataFrame(rows)
