"""Tests for covariate-adjusted baseline model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.models.covariate_adjusted import CovariateAdjustedBaseline


@pytest.fixture
def phenotype_df():
    return pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(1, 7)],
        "trait_name": ["weight"] * 6,
        "trait_value": [10.0, 12.0, 8.0, 15.0, 11.0, 9.0],
    })


@pytest.fixture
def covariates_df():
    return pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(1, 7)],
        "family_id": ["F1", "F1", "F2", "F2", "F3", "F3"],
        "age": [1.0, 1.5, 2.0, 2.5, 1.0, 1.5],
    })


class TestCovariateAdjustedBaseline:
    def test_fit(self, phenotype_df, covariates_df):
        model = CovariateAdjustedBaseline(
            trait_name="weight",
            categorical_columns=["family_id"],
            numeric_columns=["age"],
        )
        model.fit(phenotype_df, covariates_df)
        assert model._is_fitted

    def test_predict(self, phenotype_df, covariates_df):
        model = CovariateAdjustedBaseline(
            trait_name="weight",
            categorical_columns=["family_id"],
            numeric_columns=["age"],
        )
        model.fit(phenotype_df, covariates_df)
        preds = model.predict(phenotype_df, covariates_df)
        assert len(preds) == 6
        assert "prediction" in preds.columns
        assert "rank" in preds.columns

    def test_output_no_missing(self, phenotype_df, covariates_df):
        model = CovariateAdjustedBaseline(trait_name="weight")
        model.fit(phenotype_df, covariates_df)
        preds = model.predict(phenotype_df, covariates_df)
        assert not preds["prediction"].isna().any()

    def test_save_load(self, phenotype_df, covariates_df, tmp_path):
        model = CovariateAdjustedBaseline(
            trait_name="weight",
            categorical_columns=["family_id"],
            numeric_columns=["age"],
        )
        model.fit(phenotype_df, covariates_df)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = CovariateAdjustedBaseline.load(path)
        preds = loaded.predict(phenotype_df, covariates_df)
        assert len(preds) == 6
