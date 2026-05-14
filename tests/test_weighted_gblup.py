"""Tests for weighted GBLUP model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.models.weighted_gblup import WeightedGBLUPModel


def make_genotype_data(n_samples=30, n_snps=100, seed=42):
    rng = np.random.default_rng(seed)
    dosage = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps)).astype(float)
    samples = [f"S{i:04d}" for i in range(1, n_samples + 1)]
    snps = [f"SNP{i:05d}" for i in range(1, n_snps + 1)]
    snp_meta = pd.DataFrame({
        "snp_id": snps, "chr": ["1"] * n_snps, "pos": range(1, n_snps + 1),
        "ref": ["A"] * n_snps, "alt": ["G"] * n_snps,
    })
    sample_meta = pd.DataFrame({"sample_id": samples})
    return GenotypeData(
        samples=samples, snps=snps, dosage=dosage,
        snp_metadata=snp_meta, sample_metadata=sample_meta, source_vcf="test",
    )


@pytest.fixture
def genotype_data():
    return make_genotype_data()


@pytest.fixture
def phenotype_df(genotype_data):
    rng = np.random.default_rng(99)
    return pd.DataFrame({
        "sample_id": genotype_data.samples,
        "trait_name": ["weight"] * len(genotype_data.samples),
        "trait_value": rng.normal(10, 2, len(genotype_data.samples)),
    })


class TestWeightedGBLUP:
    def test_fit_no_weights(self, genotype_data, phenotype_df):
        model = WeightedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        assert model._is_fitted

    def test_fit_with_weights(self, genotype_data, phenotype_df):
        weights = np.random.default_rng(7).uniform(0.5, 2.0, len(genotype_data.snps))
        model = WeightedGBLUPModel(trait_name="weight", h2=0.4, weights=weights)
        model.fit(genotype_data, phenotype_df)
        assert model._is_fitted

    def test_predict(self, genotype_data, phenotype_df):
        model = WeightedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert "GEBV" in preds.columns
        assert "rank" in preds.columns

    def test_save_load(self, genotype_data, phenotype_df, tmp_path):
        model = WeightedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        path = tmp_path / "model.joblib"
        model.save(path)
        loaded = WeightedGBLUPModel.load(path)
        assert loaded._is_fitted

    def test_negative_weights_error(self, genotype_data):
        weights = np.array([-1.0] * len(genotype_data.snps))
        pheno = pd.DataFrame({
            "sample_id": genotype_data.samples,
            "trait_name": ["weight"] * len(genotype_data.samples),
            "trait_value": np.ones(len(genotype_data.samples)),
        })
        model = WeightedGBLUPModel(trait_name="weight", weights=weights)
        with pytest.raises(ValueError):
            model.fit(genotype_data, pheno)
