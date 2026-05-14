"""Tests for DML SNP effect estimator."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.causal.dml_snp import DMLSNPConfig, run_dml_snp_effects


def make_genotype_data(n_samples=40, n_snps=50, seed=42):
    rng = np.random.default_rng(seed)
    dosage = rng.choice([0.0, 1.0, 2.0], size=(n_samples, n_snps)).astype(float)
    samples = [f"S{i:04d}" for i in range(1, n_samples + 1)]
    snps = [f"SNP{i:05d}" for i in range(1, n_snps + 1)]
    chrs = [f"chr{i % 5 + 1}" for i in range(n_snps)]
    snp_meta = pd.DataFrame({
        "snp_id": snps, "chr": chrs, "pos": range(1, n_snps + 1),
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


@pytest.fixture
def covariates_df(genotype_data):
    return pd.DataFrame({
        "sample_id": genotype_data.samples,
        "family_id": ["F1"] * 10 + ["F2"] * 10 + ["F3"] * 10 + ["F4"] * 10,
        "age": np.random.default_rng(7).uniform(1, 3, len(genotype_data.samples)),
    })


class TestDMLSNP:
    def test_runs(self, genotype_data, phenotype_df, covariates_df):
        config = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=10, random_seed=42)
        result = run_dml_snp_effects(genotype_data, phenotype_df, covariates_df, config)
        assert len(result.effects) == 10

    def test_output_has_required_columns(self, genotype_data, phenotype_df, covariates_df):
        config = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=5, random_seed=42)
        result = run_dml_snp_effects(genotype_data, phenotype_df, covariates_df, config)
        required = ["snp_id", "beta_dml", "pvalue_dml", "beta_naive", "stability_score"]
        for col in required:
            assert col in result.effects.columns

    def test_max_snps(self, genotype_data, phenotype_df, covariates_df):
        config = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=5, random_seed=42)
        result = run_dml_snp_effects(genotype_data, phenotype_df, covariates_df, config)
        assert len(result.effects) == 5

    def test_nan_dosage_rejected(self, genotype_data, phenotype_df, covariates_df):
        dosage = genotype_data.dosage.copy()
        dosage[0, 0] = np.nan
        g = GenotypeData(
            samples=genotype_data.samples, snps=genotype_data.snps,
            dosage=dosage, snp_metadata=genotype_data.snp_metadata,
            sample_metadata=genotype_data.sample_metadata, source_vcf="test",
        )
        config = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=5)
        with pytest.raises(ValueError, match="NaN"):
            run_dml_snp_effects(g, phenotype_df, covariates_df, config)

    def test_monomorphic_handled(self, genotype_data, phenotype_df):
        dosage = np.zeros((len(genotype_data.samples), 10))
        g = GenotypeData(
            samples=genotype_data.samples,
            snps=[f"SNP{i:05d}" for i in range(1, 11)],
            dosage=dosage,
            snp_metadata=pd.DataFrame({
                "snp_id": [f"SNP{i:05d}" for i in range(1, 11)],
                "chr": ["1"] * 10, "pos": range(1, 11),
                "ref": ["A"] * 10, "alt": ["G"] * 10,
            }),
            sample_metadata=genotype_data.sample_metadata,
            source_vcf="test",
        )
        cov = pd.DataFrame({"sample_id": genotype_data.samples})
        config = DMLSNPConfig(trait_name="weight", n_splits=2, max_snps=10)
        result = run_dml_snp_effects(g, phenotype_df, cov, config)
        assert len(result.effects) == 10  # Should not crash

    def test_confounder_columns(self, genotype_data, phenotype_df, covariates_df):
        config = DMLSNPConfig(
            trait_name="weight", n_splits=2, max_snps=5, random_seed=42,
            confounder_columns=["age"], numeric_columns=["age"],
        )
        result = run_dml_snp_effects(genotype_data, phenotype_df, covariates_df, config)
        assert len(result.effects) == 5
