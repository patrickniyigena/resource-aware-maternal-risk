"""Reproduce preparation and representative development fits in scratch space.

No tracked scientific results or held-out predictions are overwritten.
"""

import json
import platform
import shutil
import site
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from maternal_risk.acquisition import verify_file
from maternal_risk.audit import run_audit
from maternal_risk.data import ROOT
from maternal_risk.evaluation import classification_metrics
from maternal_risk.final_evaluation import verify_final_outputs
from maternal_risk.modeling import build_pipeline, load_development
from maternal_risk.protocol import prepare_protocol
from maternal_risk.provenance import text_sha256


def main() -> None:
    """Rebuild data, compare fits, and record isolated-environment evidence.

    Raises:
        RuntimeError: If Python exposes system or user site packages.
        AssertionError: If a reproduced result differs from frozen evidence.
        ValueError: If source or final artifact verification fails.
    """
    started = perf_counter()
    config_path = Path(sys.prefix) / "pyvenv.cfg"
    config_text = config_path.read_text(encoding="utf-8").lower()
    if (
        sys.prefix == sys.base_prefix
        or site.ENABLE_USER_SITE
        or "include-system-site-packages = false" not in config_text
    ):
        raise RuntimeError(
            "Run inside an isolated venv without system packages"
        )
    manifest = json.loads((ROOT / "data/manifest.json").read_bytes())
    expected_audit = json.loads(
        (ROOT / "results/audit/summary.json").read_bytes()
    )
    expected_protocol = json.loads(
        (ROOT / "results/protocol/v1_summary.json").read_bytes()
    )
    baseline_config = json.loads(
        (ROOT / "configs/baselines_v1.json").read_bytes()
    )
    expected_scores = json.loads(
        (ROOT / "results/baselines/metrics.json").read_bytes()
    )
    checks: dict[str, str] = {}
    scratch_parent = ROOT / "tmp"
    scratch_parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="reproduce-", dir=scratch_parent
    ) as folder:
        scratch = Path(folder)
        for relative in ("configs/protocol_v1.json", "data/manifest.json"):
            destination = scratch / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, destination)
        for entry in manifest["files"]:
            verify_file(ROOT / entry["path"], entry)
            destination = scratch / entry["path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / entry["path"], destination)
        assert run_audit(scratch) == expected_audit, "Audit summary differs"
        for name in ("column_profiles.csv", "missingness_by_class.csv"):
            relative = f"results/audit/{name}"
            assert text_sha256(scratch / relative) == text_sha256(
                ROOT / relative
            ), relative
        checks["source_and_audit"] = (
            "matched pinned source and aggregate checksums"
        )
        assert prepare_protocol(scratch) == expected_protocol, (
            "Protocol differs"
        )
        checks["preparation_and_splits"] = (
            "all six prepared CSV hashes and split summary match"
        )
        for dataset in ("bangladesh", "tanzania"):
            data = load_development(dataset, scratch)
            labels = data.metadata["target"].to_numpy(dtype=np.int64)
            valid = data.metadata["cv_fold"].eq(0).to_numpy()
            pipeline = build_pipeline(
                "logistic_regression",
                baseline_config["models"]["logistic_regression"],
                [str(column) for column in data.features.columns],
                baseline_config["seed"],
                len(data.classes),
            )
            pipeline.fit(data.features.loc[~valid], labels[~valid])
            probabilities = pipeline.predict_proba(data.features.loc[valid])
            scores = classification_metrics(
                labels[valid],
                pipeline.predict(data.features.loc[valid]),
                probabilities,
                data.classes,
            )
            expected = expected_scores[f"{dataset}/logistic_regression/0"]
            for metric in (
                "macro_f1",
                "high_risk_recall",
                "severe_under_triage",
                "log_loss",
            ):
                np.testing.assert_allclose(
                    scores[metric],
                    expected[metric],
                    rtol=0,
                    atol=1e-8,
                    err_msg=metric,
                )
            assert scores["confusion_matrix"] == expected["confusion_matrix"]
            checks[f"{dataset}_development_fold_0"] = (
                "LR metrics match at absolute tolerance 1e-8; confusion exact"
            )
    verify_final_outputs()
    checks["frozen_final_artifacts"] = (
        "all saved input/output hashes verified; no test predictions generated"
    )
    report = {
        "scope": "isolated dependencies; reused verified local raw sources",
        "independent_reproduction": False,
        "full_experiment_refit": False,
        "submission_package_checked": False,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "isolated_environment": True,
        "seconds": round(perf_counter() - started, 3),
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "xgboost",
                "joblib",
                "streamlit",
            )
        },
        "checks": checks,
    }
    output = ROOT / "results/reproduction/verification.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
