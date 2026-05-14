"""Tests for phenotype ranking baseline model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.models.phenotype_baseline import PhenotypeRankingBaseline
from caugebv.models.base import ModelResult


@pytest.fixture
def phenotype_df():
    return pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(1, 6)],
        "trait_name": ["weight"] * 5,
        "trait_value": [10.0, 30.0, 20.0, 50.0, 40.0],
    })


class TestPhenotypeBaseline:
    def test_fit(self, phenotype_df):
        model = PhenotypeRankingBaseline(trait_name="weight")
        model.fit(phenotype_df)
        assert model._is_fitted

    def test_predict(self, phenotype_df):
        model = PhenotypeRankingBaseline(trait_name="weight")
        model.fit(phenotype_df)
        preds = model.predict(phenotype_df)
        assert len(preds) == 5
        assert "prediction" in preds.columns
        assert "rank" in preds.columns
        assert "EBV" in preds.columns

    def test_rank_correct(self, phenotype_df):
        model = PhenotypeRankingBaseline(trait_name="weight")
        model.fit(phenotype_df)
        preds = model.predict(phenotype_df)
        # Best sample (highest value) should be rank 1
        best = preds.loc[preds["rank"] == 1, "sample_id"].iloc[0]
        assert best == "S4"  # value 50.0

    def test_save_load(self, phenotype_df, tmp_path):
        model = PhenotypeRankingBaseline(trait_name="weight")
        model.fit(phenotype_df)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = PhenotypeRankingBaseline.load(path)
        preds = loaded.predict(phenotype_df)
        assert len(preds) == 5

    def test_model_result(self, phenotype_df):
        model = PhenotypeRankingBaseline(trait_name="weight")
        model.fit(phenotype_df)
        result = model.to_model_result(phenotype_df)
        assert isinstance(result, ModelResult)
        assert result.model_name == "phenotype"
        assert len(result.predictions) == 5
