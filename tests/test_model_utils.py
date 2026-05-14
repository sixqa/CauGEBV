"""Tests for model utility functions."""

import numpy as np
import pandas as pd
import pytest
from caugebv.models.utils import (
    filter_trait_dataframe, align_phenotype_to_samples,
    rank_predictions, save_model_joblib, load_model_joblib,
    check_no_nan_dosage, check_snp_order,
)


class TestFilterTraitDataFrame:
    def test_filter_existing_trait(self):
        df = pd.DataFrame({
            "sample_id": ["S1", "S2", "S1"],
            "trait_name": ["weight", "weight", "length"],
            "trait_value": [10, 20, 30],
        })
        result = filter_trait_dataframe(df, "weight")
        assert len(result) == 2
        assert (result["trait_name"] == "weight").all()

    def test_filter_missing_trait(self):
        df = pd.DataFrame({"sample_id": ["S1"], "trait_name": ["weight"], "trait_value": [10]})
        with pytest.raises(ValueError):
            filter_trait_dataframe(df, "nonexistent")


class TestAlignPhenotypeToSamples:
    def test_align_basic(self):
        df = pd.DataFrame({
            "sample_id": ["S1", "S2", "S3"],
            "trait_value": [10.0, 20.0, 30.0],
        })
        y = align_phenotype_to_samples(df, ["S3", "S1", "S2"])
        assert list(y) == [30.0, 10.0, 20.0]

    def test_missing_sample(self):
        df = pd.DataFrame({"sample_id": ["S1"], "trait_value": [10.0]})
        y = align_phenotype_to_samples(df, ["S1", "S2"])
        assert y[0] == 10.0
        assert np.isnan(y[1])


class TestRankPredictions:
    def test_rank_descending(self):
        df = pd.DataFrame({"prediction": [10, 30, 20]})
        result = rank_predictions(df, "prediction")
        assert result["rank"].tolist() == [3, 1, 2]

    def test_rank_ascending(self):
        df = pd.DataFrame({"prediction": [10, 30, 20]})
        result = rank_predictions(df, "prediction", ascending=True)
        assert result["rank"].tolist() == [1, 3, 2]


class TestModelIO:
    def test_save_load(self, tmp_path):
        model = {"data": np.array([1, 2, 3])}
        path = tmp_path / "model.joblib"
        save_model_joblib(model, path)
        loaded = load_model_joblib(path)
        assert list(loaded["data"]) == [1, 2, 3]


class TestCheckNoNaNDosage:
    def test_no_nan_passes(self):
        check_no_nan_dosage(np.array([[0.0, 1.0], [2.0, 0.0]]))

    def test_with_nan_raises(self):
        with pytest.raises(ValueError, match="NaN"):
            check_no_nan_dosage(np.array([[0.0, np.nan]]))


class TestCheckSNPOrder:
    def test_match_passes(self):
        check_snp_order(["snp1", "snp2"], ["snp1", "snp2"])

    def test_mismatch_raises(self):
        with pytest.raises(ValueError, match="SNP order"):
            check_snp_order(["snp1", "snp2"], ["snp2", "snp1"])
