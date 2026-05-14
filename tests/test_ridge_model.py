"""Tests for Ridge GEBV model."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.models.ridge_gebv import RidgeGEBVModel


def make_genotype_data(n_samples=20, n_snps=50, seed=42):
    rng = np.random.default_rng(seed)
    dosage = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps))
    samples = [f"S{i:04d}" for i in range(1, n_samples + 1)]
    snps = [f"SNP{i:05d}" for i in range(1, n_snps + 1)]
    snp_meta = pd.DataFrame({
        "snp_id": snps, "chr": ["1"] * n_snps, "pos": range(1, n_snps + 1),
        "ref": ["A"] * n_snps, "alt": ["G"] * n_snps,
    })
    sample_meta = pd.DataFrame({"sample_id": samples})
    return GenotypeData(
        samples=samples, snps=snps, dosage=dosage.astype(float),
        snp_metadata=snp_meta, sample_metadata=sample_meta, source_vcf="test",
    )


@pytest.fixture
def genotype_data():
    return make_genotype_data()


@pytest.fixture
def phenotype_df(genotype_data):
    return pd.DataFrame({
        "sample_id": genotype_data.samples,
        "trait_name": ["weight"] * len(genotype_data.samples),
        "trait_value": np.random.default_rng(99).normal(10, 2, len(genotype_data.samples)),
    })


class TestRidgeGEBVModel:
    def test_fit(self, genotype_data, phenotype_df):
        model = RidgeGEBVModel(trait_name="weight")
        model.fit(genotype_data, phenotype_df)
        assert model._is_fitted

    def test_predict(self, genotype_data, phenotype_df):
        model = RidgeGEBVModel(trait_name="weight", use_cv=False, alpha=1.0)
        model.fit(genotype_data, phenotype_df)
        preds = model.predict(genotype_data)
        assert len(preds) == len(genotype_data.samples)
        assert "GEBV" in preds.columns
        assert "rank" in preds.columns

    def test_snp_effects_count(self, genotype_data, phenotype_df):
        model = RidgeGEBVModel(trait_name="weight", use_cv=False, alpha=1.0)
        model.fit(genotype_data, phenotype_df)
        effects = model.get_snp_effects()
        assert len(effects) == len(genotype_data.snps)

    def test_save_load(self, genotype_data, phenotype_df, tmp_path):
        model = RidgeGEBVModel(trait_name="weight", use_cv=False, alpha=1.0)
        model.fit(genotype_data, phenotype_df)
        path = tmp_path / "model.joblib"
        model.save(path)

        loaded = RidgeGEBVModel.load(path)
        preds = loaded.predict(genotype_data)
        assert len(preds) == len(genotype_data.samples)
        assert loaded._is_fitted

    def test_snp_order_mismatch(self, genotype_data, phenotype_df, tmp_path):
        model = RidgeGEBVModel(trait_name="weight", use_cv=False, alpha=1.0)
        model.fit(genotype_data, phenotype_df)

        # Create genotype data with different SNP IDs
        g2 = make_genotype_data(n_samples=20, n_snps=50, seed=42)
        # Manually change SNP IDs to be different
        g2 = GenotypeData(
            samples=g2.samples, snps=["DIFF_" + s for s in g2.snps],
            dosage=g2.dosage, snp_metadata=g2.snp_metadata,
            sample_metadata=g2.sample_metadata, source_vcf="test",
        )
        with pytest.raises(ValueError):
            model.predict(g2)

    def test_nan_dosage_rejected(self):
        dosage = np.array([[0.0, np.nan], [1.0, 0.0]])
        g = make_genotype_data(n_samples=2, n_snps=2)
        g = GenotypeData(
            samples=g.samples[:2], snps=g.snps[:2], dosage=dosage,
            snp_metadata=g.snp_metadata.iloc[:2], sample_metadata=g.sample_metadata.iloc[:2],
            source_vcf="test",
        )
        pheno = pd.DataFrame({
            "sample_id": g.samples, "trait_name": ["weight", "weight"],
            "trait_value": [10.0, 20.0],
        })
        model = RidgeGEBVModel(trait_name="weight")
        with pytest.raises(ValueError, match="NaN"):
            model.fit(g, pheno)
