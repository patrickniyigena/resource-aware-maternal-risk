"""Build deterministic grouped test and development-fold assignments."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_splits(
    metadata: pd.DataFrame,
    seed: int,
    outer_folds: int = 5,
    test_fold: int = 0,
    development_folds: int = 5,
) -> pd.DataFrame:
    """Reserve a test fold and assign CV folds within development data.

    Args:
        metadata: Aligned record_id, target, and duplicate_group columns.
        seed: Fixed random seed, shared across model/tier comparisons.
        outer_folds: Number of outer folds; five reserves roughly 20%.
        test_fold: Prespecified outer fold held out as the test set.
        development_folds: Number of validation folds within development.

    Returns:
        Local manifest with partition and cv_fold (-1 for test records).
        Duplicate groups cannot cross any partition or CV boundary.

    Raises:
        ValueError: If inputs cannot support the requested class/group splits.
    """
    if not 0 <= test_fold < outer_folds:
        raise ValueError("test_fold must select an existing outer fold")
    if metadata["record_id"].duplicated().any():
        raise ValueError("Split input contains duplicate record IDs")
    result = metadata.reset_index(drop=True).copy()
    labels = result["target"]
    groups = result["duplicate_group"]
    if result.groupby("target")["duplicate_group"].nunique().min() < max(
        outer_folds, development_folds
    ):
        raise ValueError("Insufficient independent groups per class")
    splitter = StratifiedGroupKFold(
        n_splits=outer_folds, shuffle=True, random_state=seed
    )
    development, test = list(splitter.split(result, labels, groups))[test_fold]
    result["partition"] = "development"
    result["cv_fold"] = -1
    result.loc[test, "partition"] = "test"
    development_data = result.iloc[development]
    inner = StratifiedGroupKFold(
        n_splits=development_folds, shuffle=True, random_state=seed + 1
    )
    for fold, (_, validation) in enumerate(
        inner.split(
            development_data,
            development_data["target"],
            development_data["duplicate_group"],
        )
    ):
        result.loc[development_data.index[validation], "cv_fold"] = fold
    if result.groupby("duplicate_group")["partition"].nunique().max() != 1:
        raise ValueError("A duplicate group crosses the test boundary")
    if result.groupby("duplicate_group")["cv_fold"].nunique().max() != 1:
        raise ValueError("A duplicate group crosses CV folds")
    expected = set(labels.unique())
    for _, subset in result.groupby(["partition", "cv_fold"]):
        if set(subset["target"].unique()) != expected:
            raise ValueError("A partition is missing a target class")
    return result
