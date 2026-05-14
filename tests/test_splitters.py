"""Tests for cross-validation splitters."""

import numpy as np
import pandas as pd
import pytest
from caugebv.benchmark.splitters import (
    Split,
    make_random_kfold_splits,
    make_group_holdout_splits,
    make_leave_one_family_out_splits,
    make_population_holdout_splits,
    make_batch_holdout_splits,
    make_pond_holdout_splits,
)


@pytest.fixture
def sample_ids_20():
    return [f"S{i:04d}" for i in range(1, 21)]


@pytest.fixture
def sample_meta():
    return pd.DataFrame({
        "sample_id": [f"S{i:04d}" for i in range(1, 21)],
        "family_id": (["F1"] * 5 + ["F2"] * 5 + ["F3"] * 5 + ["F4"] * 5),
        "population_id": (["P1"] * 10 + ["P2"] * 10),
        "batch_id": (["B1"] * 4 + ["B2"] * 4 + ["B3"] * 4 + ["B4"] * 4 + ["B5"] * 4),
        "pond_id": (["Pond1"] * 10 + ["Pond2"] * 10),
    })


class TestRandomKFold:
    def test_no_overlap(self, sample_ids_20):
        splits = make_random_kfold_splits(sample_ids_20, n_splits=5)
        for s in splits:
            assert len(set(s.train_samples) & set(s.test_samples)) == 0

    def test_covers_all_samples(self, sample_ids_20):
        splits = make_random_kfold_splits(sample_ids_20, n_splits=5)
        all_test = set()
        for s in splits:
            all_test.update(s.test_samples)
        assert all_test == set(sample_ids_20)

    def test_reproducible(self, sample_ids_20):
        s1 = make_random_kfold_splits(sample_ids_20, n_splits=5, random_seed=42)
        s2 = make_random_kfold_splits(sample_ids_20, n_splits=5, random_seed=42)
        for a, b in zip(s1, s2):
            assert a.train_samples == b.train_samples
            assert a.test_samples == b.test_samples

    def test_split_type(self, sample_ids_20):
        splits = make_random_kfold_splits(sample_ids_20)
        for s in splits:
            assert s.split_type == "random_kfold"
            assert "fold_" in s.fold_id


class TestGroupHoldout:
    def test_family_holdout_no_overlap(self, sample_meta):
        splits = make_leave_one_family_out_splits(sample_meta)
        for s in splits:
            assert len(set(s.train_samples) & set(s.test_samples)) == 0

    def test_family_holdout_one_family_per_test(self, sample_meta):
        splits = make_leave_one_family_out_splits(sample_meta)
        for s in splits:
            test_families = sample_meta.loc[
                sample_meta["sample_id"].isin(s.test_samples), "family_id"
            ].unique()
            assert len(test_families) == 1

    def test_population_holdout(self, sample_meta):
        splits = make_population_holdout_splits(sample_meta)
        assert len(splits) == 2  # P1, P2
        for s in splits:
            assert len(set(s.train_samples) & set(s.test_samples)) == 0

    def test_batch_holdout(self, sample_meta):
        splits = make_batch_holdout_splits(sample_meta)
        assert len(splits) == 5  # B1-B5

    def test_pond_holdout(self, sample_meta):
        splits = make_pond_holdout_splits(sample_meta)
        assert len(splits) == 2

    def test_group_too_small_skipped(self, sample_meta):
        # All families have 5 samples which is >= default min_test_size=1
        splits = make_group_holdout_splits(sample_meta, "family_id", min_test_size=10)
        assert len(splits) == 0  # All families have 5 < 10
