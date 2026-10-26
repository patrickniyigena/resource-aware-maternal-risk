"""Classification metrics with explicit high-risk error denominators."""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)


def classification_metrics(
    truth: NDArray[np.int64],
    prediction: NDArray[np.int64],
    probabilities: NDArray[np.float64],
    classes: list[int],
) -> dict[str, Any]:
    """Calculate aggregate metrics in the explicitly supplied class order.

    Args:
        truth: True labels for validation records only.
        prediction: Predicted labels aligned with truth.
        probabilities: Record-by-class probabilities in classes order.
        classes: Ascending low-to-high encoded classes, including all labels.

    Returns:
        JSON-compatible metrics, supports, and confusion matrices. Recall
        and under-triage are None when there are no true high-risk records.
        Binary high-to-mid is None because that class does not exist.
        Probability sums within 1e-6 of one are normalized in float64
        before log loss to handle estimator floating-point drift.

    Raises:
        ValueError: If shapes, class encodings, or probabilities are invalid.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if not classes or classes != sorted(set(classes)):
        raise ValueError("Classes must be unique and ordered low to high")
    if truth.size == 0 or prediction.shape != truth.shape:
        raise ValueError("Labels must have equal nonzero length")
    if probabilities.shape != (truth.size, len(classes)):
        raise ValueError("Probability columns must match class order")
    if (
        not np.isin(truth, classes).all()
        or not np.isin(prediction, classes).all()
    ):
        raise ValueError("Labels outside the declared class set")
    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("Invalid probability values")
    # Normalize only validated floating-point drift, not invalid outputs.
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    matrix = confusion_matrix(truth, prediction, labels=classes)
    support = matrix.sum(axis=1)
    normalized = np.divide(
        matrix,
        support[:, None],
        out=np.zeros_like(matrix, dtype=float),
        where=support[:, None] != 0,
    )
    high = int(support[-1])
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, labels=classes, zero_division=0
    )
    return {
        "n": int(truth.size),
        "n_high": high,
        "macro_f1": float(
            f1_score(
                truth,
                prediction,
                labels=classes,
                average="macro",
                zero_division=0,
            )
        ),
        "high_risk_recall": float(matrix[-1, -1] / high) if high else None,
        "severe_under_triage": float(matrix[-1, 0] / high) if high else None,
        "high_to_mid": float(matrix[-1, 1] / high)
        if high and len(classes) == 3
        else None,
        "log_loss": float(log_loss(truth, probabilities, labels=classes)),
        "class_order": classes,
        "confusion_matrix": matrix.tolist(),
        "confusion_normalized": normalized.tolist(),
        "per_class": [
            {
                "class": label,
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, label in enumerate(classes)
        ],
    }
