"""Tests for Fast GBLUP model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.models.fast_gblup import FastGBLUPModel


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


class TestFastGBLUP:
    def test_fit(self, genotype_data, phenotype_df):
        model = FastGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        assert model._is_fitted

    def test_predict(self, genotype_data, phenotype_df):
        model = FastGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert "GEBV" in preds.columns
        assert "rank" in preds.columns

    def test_h2_parameter(self, genotype_data, phenotype_df):
        m1 = FastGBLUPModel(trait_name="weight", h2=0.1)
        m1.fit(genotype_data, phenotype_df)
        m2 = FastGBLUPModel(trait_name="weight", h2=0.9)
        m2.fit(genotype_data, phenotype_df)
        assert m1._is_fitted and m2._is_fitted

    def test_save_load(self, genotype_data, phenotype_df, tmp_path):
        model = FastGBLUPModel(trait_name="weight", h2=0.4)
        model.fit(genotype_data, phenotype_df)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = FastGBLUPModel.load(path)
        preds = loaded.predict(genotype_data)
        assert len(preds) > 0

    def test_nan_dosage_rejected(self):
        dosage = np.array([[0.0, np.nan], [1.0, 0.0]])
        g = make_genotype_data(n_samples=2, n_snps=2)
        g = GenotypeData(
            samples=g.samples[:2], snps=g.snps[:2], dosage=dosage,
            snp_metadata=g.snp_metadata.iloc[:2],
            sample_metadata=g.sample_metadata.iloc[:2], source_vcf="test",
        )
        pheno = pd.DataFrame({
            "sample_id": g.samples, "trait_name": ["weight"] * 2, "trait_value": [10.0, 20.0],
        })
        model = FastGBLUPModel(trait_name="weight")
        with pytest.raises(ValueError, match="NaN"):
            model.fit(g, pheno)
