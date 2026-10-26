"""Verify Phase 5 evidence and freeze recipes for later evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from maternal_risk.data import ROOT
from maternal_risk.evaluation import classification_metrics
from maternal_risk.modeling import load_development
from maternal_risk.provenance import text_sha256
from maternal_risk.review_explanations import verify_calibration_outputs


def verify_review_outputs(root: Path = ROOT) -> dict[str, int]:
    """Audit provenance, development coverage, inner folds, and backgrounds.

    Args:
        root: Repository with completed calibration and explanation stages.

    Returns:
        Counts of verified OOFs, inner splits, backgrounds, and attributions.

    Raises:
        ValueError: If provenance, split isolation, or class coverage fails.
        AssertionError: If record alignment, metrics, or additivity differ.
    """
    calibration = verify_calibration_outputs(root)
    output = root / "results/review"
    explanations = json.loads(
        (output / "explanation_metadata.json").read_bytes()
    )
    if explanations["test_predictions_generated"]:
        raise ValueError("Explanations must use development data only")
    for name, expected in explanations["input_and_code_sha256"].items():
        if text_sha256(root / name) != expected:
            raise ValueError(f"Explanation input/code changed: {name}")
    for name, expected in explanations["output_sha256"].items():
        if text_sha256(output / name) != expected:
            raise ValueError(f"Explanation aggregate changed: {name}")
    for name, expected in explanations["local_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Local explanation evidence changed: {name}")
    settings = json.loads((root / "configs/review_v1.json").read_bytes())
    summary = pd.read_csv(output / "calibration_summary.csv")
    pooled = json.loads((output / "metrics.json").read_bytes())
    verified = {
        "oof_files": 0,
        "inner_manifests": 0,
        "background_files": 0,
        "attribution_files": 0,
    }
    local_dir = root / "results/predictions/review_v1"
    for dataset in summary["dataset"].unique():
        data = load_development(dataset, root)
        for row in summary.loc[summary["dataset"].eq(dataset)].itertuples():
            frame = pd.read_csv(
                local_dir / f"{dataset}_{row.candidate}.csv",
                dtype={"record_id": str, "duplicate_group": str},
            )
            for column in data.metadata:
                pd.testing.assert_series_equal(
                    frame[column], data.metadata[column]
                )
            probabilities = frame[
                [f"probability_{c}" for c in data.classes]
            ].to_numpy()
            metrics = classification_metrics(
                frame["target"].to_numpy(dtype=np.int64),
                frame["prediction"].to_numpy(dtype=np.int64),
                probabilities,
                data.classes,
            )
            expected = pooled[f"{dataset}/{row.candidate}/pooled_oof"]
            for metric in [
                "macro_f1",
                "high_risk_recall",
                "severe_under_triage",
                "log_loss",
            ]:
                np.testing.assert_allclose(
                    metrics[metric], expected[metric], atol=1e-12, rtol=1e-12
                )
            if metrics["confusion_matrix"] != expected["confusion_matrix"]:
                raise ValueError("Saved OOF confusion matrix differs")
            if row.method == "raw":
                previous = pd.read_csv(
                    root
                    / f"results/predictions/resources_v1/{dataset}"
                    / f"{row.tier}_{row.model}.csv",
                    dtype={"record_id": str, "duplicate_group": str},
                )
                pd.testing.assert_frame_equal(
                    frame, previous, check_exact=False, atol=1e-12, rtol=1e-12
                )
            verified["oof_files"] += 1
        for stratum in settings["candidates"][dataset]:
            for fold in range(5):
                frame = pd.read_csv(
                    local_dir / f"{dataset}_{stratum}_{fold}_inner.csv",
                    dtype={"record_id": str, "duplicate_group": str},
                )
                expected = data.metadata.loc[
                    data.metadata["cv_fold"].ne(fold)
                ].reset_index(drop=True)
                pd.testing.assert_frame_equal(
                    frame[list(expected.columns)], expected
                )
                if set(frame["inner_calibration_fold"]) != set(
                    range(settings["inner_folds"])
                ):
                    raise ValueError("Inner fold count differs")
                if (
                    frame.groupby("duplicate_group")["inner_calibration_fold"]
                    .nunique()
                    .max()
                    != 1
                ):
                    raise ValueError("Duplicate groups cross inner boundaries")
                for inner in range(settings["inner_folds"]):
                    mask = frame["inner_calibration_fold"].eq(inner)
                    for selected in [mask, ~mask]:
                        if set(frame.loc[selected, "target"]) != set(
                            data.classes
                        ):
                            raise ValueError(
                                "An inner partition lacks a class"
                            )
                verified["inner_manifests"] += 1
        for name in explanations["local_sha256"]:
            if not Path(name).name.startswith(f"{dataset}_"):
                continue
            frame = pd.read_csv(
                root / name, dtype={"record_id": str, "duplicate_group": str}
            )
            filename = Path(name).stem
            tag = "_background_" if "_background_" in filename else "_shap_"
            fold = int(filename.split(tag)[0].rsplit("_", 1)[-1])
            expected = data.metadata.set_index("record_id").loc[
                frame["record_id"]
            ]
            for column in [
                "target",
                "duplicate_group",
                "partition",
                "cv_fold",
            ]:
                np.testing.assert_array_equal(
                    frame[column].to_numpy(), expected[column].to_numpy()
                )
            if tag == "_background_":
                if frame["cv_fold"].eq(fold).any():
                    raise ValueError("Background contains outer validation")
                verified["background_files"] += 1
            else:
                if not frame["cv_fold"].eq(fold).all():
                    raise ValueError("Explained rows are outside validation")
                shap_columns = [c for c in frame if str(c).startswith("shap_")]
                reconstructed = frame["base_probability"] + frame[
                    shap_columns
                ].sum(axis=1)
                np.testing.assert_allclose(
                    reconstructed, frame["high_probability"], atol=2e-6, rtol=0
                )
                verified["attribution_files"] += 1
    if calibration["outer_candidate_fits"] != len(
        pd.read_csv(output / "calibration_folds.csv")
    ):
        raise ValueError("Calibration fit count differs")
    return verified


def freeze_evaluation_plan(root: Path = ROOT) -> Path:
    """Freeze selected recipes and provenance without evaluating test records.

    Args:
        root: Repository containing completed Phase 5 development results.

    Returns:
        Path of the immutable final-evaluation configuration.

    Raises:
        ValueError: If an existing frozen plan differs or verification fails.
    """
    verify_review_outputs(root)
    output = root / "results/review"
    selection = json.loads((output / "selected_recipes.json").read_bytes())
    selection["status"] = "frozen_for_later_test_evaluation"
    selection["provenance"] = {
        name: text_sha256(root / name)
        for name in [
            "configs/protocol_v1.json",
            "configs/baselines_v1.json",
            "configs/review_v1.json",
            "results/protocol/v1_summary.json",
            "results/review/calibration_metadata.json",
            "results/review/explanation_metadata.json",
            "results/review/selected_recipes.json",
        ]
    }
    text = json.dumps(selection, indent=2) + "\n"
    path = root / "configs/final_evaluation_v1.json"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(
            "Existing final plan differs; version changes explicitly"
        )
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
