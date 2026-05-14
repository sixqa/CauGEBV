"""Tests for GWAS-assisted GBLUP model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.models.gwas_assisted_gblup import GWASAssistedGBLUPModel


def make_genotype_data(n_samples=40, n_snps=100, seed=42):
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


class TestGWASAssistedGBLUP:
    def test_fit(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        assert model._is_fitted

    def test_predict(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert "GEBV" in preds.columns
        assert "rank" in preds.columns

    def test_gwas_results(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        gwas = model.get_gwas_results()
        assert len(gwas) == len(genotype_data.snps)
        assert "pvalue" in gwas.columns

    def test_snp_weights(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        weights_df = model.get_snp_weights()
        assert len(weights_df) == len(genotype_data.snps)
        assert "weight" in weights_df.columns

    def test_save_load(self, genotype_data, phenotype_df, tmp_path):
        model = GWASAssistedGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = GWASAssistedGBLUPModel.load(path)
        assert loaded._is_fitted

    def test_neg_log_p_weight_method(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(
            trait_name="weight", h2=0.4, weight_method="neg_log_p",
        )
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert len(preds) > 0

    def test_abs_beta_weight_method(self, genotype_data, phenotype_df):
        model = GWASAssistedGBLUPModel(
            trait_name="weight", h2=0.4, weight_method="abs_beta",
        )
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert len(preds) > 0
