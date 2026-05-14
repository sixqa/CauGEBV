"""
Cross-validation splitters for CauGEBV benchmark module.

Provides split functions for random k-fold, group holdout,
leave-one-family-out, population holdout, batch holdout,
and pond holdout validation.
"""

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd


@dataclass
class Split:
    """A single train/test split for cross-validation."""

    split_type: str
    fold_id: str
    train_samples: list[str]
    test_samples: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        overlap = set(self.train_samples) & set(self.test_samples)
        if overlap:
            raise ValueError(
                f"Train/test overlap detected: {len(overlap)} samples"
            )


def make_random_kfold_splits(
    sample_ids: list[str],
    n_splits: int = 5,
    random_seed: int = 20260511,
) -> list[Split]:
    """Generate random k-fold splits.

    Args:
        sample_ids: List of sample IDs.
        n_splits: Number of folds (default 5).
        random_seed: Random seed for reproducibility.

    Returns:
        List of Split objects.
    """
    rng = np.random.default_rng(random_seed)
    indices = rng.permutation(len(sample_ids))
    fold_sizes = np.full(n_splits, len(sample_ids) // n_splits, dtype=int)
    fold_sizes[: len(sample_ids) % n_splits] += 1

    splits = []
    start = 0
    for i in range(n_splits):
        end = start + fold_sizes[i]
        test_idx = indices[start:end]
        train_idx = np.concatenate([indices[:start], indices[end:]])

        splits.append(Split(
            split_type="random_kfold",
            fold_id=f"fold_{i + 1:02d}",
            train_samples=[sample_ids[j] for j in train_idx],
            test_samples=[sample_ids[j] for j in test_idx],
            metadata={"fold": i + 1, "n_train": len(train_idx), "n_test": len(test_idx)},
        ))
        start = end

    return splits


def make_group_holdout_splits(
    sample_metadata: pd.DataFrame,
    group_col: str,
    sample_col: str = "sample_id",
    min_test_size: int = 1,
    split_type_prefix: str = "group_holdout",
) -> list[Split]:
    """Generate leave-one-group-out splits.

    Each group is held out as test set exactly once.

    Args:
        sample_metadata: DataFrame with sample IDs and group assignments.
        group_col: Column name for group ID.
        sample_col: Column name for sample ID.
        min_test_size: Minimum test set size (smaller groups are skipped).
        split_type_prefix: Prefix for split_type field.

    Returns:
        List of Split objects.
    """
    groups = sample_metadata[group_col].unique()
    splits = []

    for group in sorted(groups):
        test_samples = sample_metadata.loc[
            sample_metadata[group_col] == group, sample_col
        ].tolist()

        if len(test_samples) < min_test_size:
            continue

        train_samples = sample_metadata.loc[
            sample_metadata[group_col] != group, sample_col
        ].tolist()

        splits.append(Split(
            split_type=split_type_prefix,
            fold_id=f"{group_col}_{group}",
            train_samples=train_samples,
            test_samples=test_samples,
            metadata={
                "group_col": group_col,
                "holdout_group": group,
                "n_train": len(train_samples),
                "n_test": len(test_samples),
            },
        ))

    return splits


def make_leave_one_family_out_splits(
    sample_metadata: pd.DataFrame,
    sample_col: str = "sample_id",
    family_col: str = "family_id",
) -> list[Split]:
    """Generate leave-one-family-out splits.

    Args:
        sample_metadata: DataFrame with sample and family columns.
        sample_col: Column name for sample ID.
        family_col: Column name for family ID.

    Returns:
        List of Split objects.
    """
    return make_group_holdout_splits(
        sample_metadata,
        group_col=family_col,
        sample_col=sample_col,
        split_type_prefix="leave_one_family_out",
    )


def make_population_holdout_splits(
    sample_metadata: pd.DataFrame,
    sample_col: str = "sample_id",
    population_col: str = "population_id",
) -> list[Split]:
    """Generate population holdout splits.

    Args:
        sample_metadata: DataFrame with sample and population columns.
        sample_col: Column name for sample ID.
        population_col: Column name for population ID.

    Returns:
        List of Split objects.
    """
    return make_group_holdout_splits(
        sample_metadata,
        group_col=population_col,
        sample_col=sample_col,
        split_type_prefix="population_holdout",
    )


def make_batch_holdout_splits(
    sample_metadata: pd.DataFrame,
    sample_col: str = "sample_id",
    batch_col: str = "batch_id",
) -> list[Split]:
    """Generate batch holdout splits.

    Args:
        sample_metadata: DataFrame with sample and batch columns.
        sample_col: Column name for sample ID.
        batch_col: Column name for batch ID.

    Returns:
        List of Split objects.
    """
    return make_group_holdout_splits(
        sample_metadata,
        group_col=batch_col,
        sample_col=sample_col,
        split_type_prefix="batch_holdout",
    )


def make_pond_holdout_splits(
    sample_metadata: pd.DataFrame,
    sample_col: str = "sample_id",
    pond_col: str = "pond_id",
) -> list[Split]:
    """Generate pond holdout splits.

    Args:
        sample_metadata: DataFrame with sample and pond columns.
        sample_col: Column name for sample ID.
        pond_col: Column name for pond ID.

    Returns:
        List of Split objects.
    """
    return make_group_holdout_splits(
        sample_metadata,
        group_col=pond_col,
        sample_col=sample_col,
        split_type_prefix="pond_holdout",
    )
