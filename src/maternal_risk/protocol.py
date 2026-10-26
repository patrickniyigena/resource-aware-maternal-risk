"""Materialize versioned cohorts and splits without fitting models."""

import hashlib
import json
from pathlib import Path
from typing import Any

import sklearn

from maternal_risk.acquisition import verify_file
from maternal_risk.data import ROOT, load_dataset
from maternal_risk.preparation import prepare_data
from maternal_risk.provenance import text_sha256
from maternal_risk.splitting import make_splits


def write_frozen(path: Path, content: bytes) -> None:
    """Write an artifact once, or verify a repeat run is identical.

    Args:
        path: Version-specific local output path.
        content: Deterministic serialized content.

    Raises:
        ValueError: If existing content differs; create a protocol version
            instead of silently replacing a frozen cohort or partition.
    """
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Frozen artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def prepare_protocol(root: Path = ROOT) -> dict[str, Any]:
    """Verify sources and materialize protocol v1 cohorts and partitions.

    Args:
        root: Repository containing pinned data and protocol configuration.

    Returns:
        Aggregate provenance and partition counts. Local features, labels,
        exclusions, and identifiers remain Git-ignored. The heterogeneous
        JSON report is the intentional Any serialization boundary.

    Raises:
        ValueError: If checksums, version locks, or split invariants fail.
    """
    config_bytes = (root / "configs/protocol_v1.json").read_bytes()
    config = json.loads(config_bytes)
    source = json.loads((root / "data/manifest.json").read_text())
    for entry in source["files"]:
        verify_file(root / entry["path"], entry)
    report: dict[str, Any] = {
        "protocol_version": config["protocol_version"],
        "config_sha256": text_sha256(root / "configs/protocol_v1.json"),
        "sklearn_version": sklearn.__version__,
        "source_sha256": {e["path"]: e["sha256"] for e in source["files"]},
        "datasets": {},
    }
    artifacts: list[tuple[Path, bytes]] = []
    for dataset, task in config["datasets"].items():
        raw = load_dataset(dataset, root)
        prepared = prepare_data(raw, dataset, task)
        splits = make_splits(
            prepared.metadata,
            config["seed"],
            config["outer_folds"],
            config["test_fold"],
            config["development_folds"],
        )
        full = list(task["tiers"].values())[-1]
        if set(full) != set(prepared.features.columns):
            raise ValueError("Full tier does not match prepared features")
        if any(
            not set(tier).issubset(full) for tier in task["tiers"].values()
        ):
            raise ValueError("Tier contains a feature outside the allowlist")
        tables = {
            f"data/processed/v1/{dataset}_features.csv": prepared.features[
                full
            ],
            f"data/processed/v1/{dataset}_exclusions.csv": prepared.exclusions,
            f"data/splits/v1/{dataset}.csv": splits,
        }
        hashes = {}
        for relative, frame in tables.items():
            content = frame.to_csv(index=False, lineterminator="\n").encode()
            artifacts.append((root / relative, content))
            hashes[relative] = hashlib.sha256(content).hexdigest()
        report["datasets"][dataset] = {
            "raw_rows": len(raw),
            "eligible_rows": len(splits),
            "excluded_rows": len(prepared.exclusions),
            "features": full,
            "feature_missing": {
                str(k): int(v)
                for k, v in prepared.features.isna().sum().items()
            },
            "newly_invalidated_numeric": prepared.invalidated_counts,
            "partition_class_counts": splits.groupby(["partition", "target"])
            .size()
            .rename("records")
            .reset_index()
            .to_dict("records"),
            "development_fold_class_counts": splits.query(
                "partition == 'development'"
            )
            .groupby(["cv_fold", "target"])
            .size()
            .rename("records")
            .reset_index()
            .to_dict("records"),
            "artifact_sha256": hashes,
        }
    content = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    artifacts.append((root / "results/protocol/v1_summary.json", content))
    for path, blob in artifacts:
        if path.exists() and path.read_bytes() != blob:
            raise ValueError(f"Frozen artifact differs: {path}")
    for path, blob in artifacts:
        write_frozen(path, blob)
    return report
