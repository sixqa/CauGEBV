"""Tests for GWAS scanner."""

import numpy as np
import pandas as pd
import pytest
from caugebv.io.vcf_reader import GenotypeData
from caugebv.causal.gwas_scan import run_single_snp_gwas


def make_genotype_data(n_samples=50, n_snps=100, seed=42):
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


class TestGWASScan:
    def test_returns_correct_columns(self, genotype_data, phenotype_df):
        results = run_single_snp_gwas(genotype_data, phenotype_df, "weight")
        assert "snp_id" in results.columns
        assert "beta" in results.columns
        assert "pvalue" in results.columns
        assert "maf" in results.columns

    def test_output_snp_count(self, genotype_data, phenotype_df):
        results = run_single_snp_gwas(genotype_data, phenotype_df, "weight")
        assert len(results) == len(genotype_data.snps)

    def test_monomorphic_handled(self, genotype_data, phenotype_df):
        dosage = np.zeros((len(genotype_data.samples), len(genotype_data.snps)))
        g = GenotypeData(
            samples=genotype_data.samples, snps=genotype_data.snps, dosage=dosage,
            snp_metadata=genotype_data.snp_metadata,
            sample_metadata=genotype_data.sample_metadata, source_vcf="test",
        )
        results = run_single_snp_gwas(g, phenotype_df, "weight", skip_monomorphic=True)
        assert len(results) == len(g.snps)

    def test_nan_dosage_rejected(self, genotype_data, phenotype_df):
        dosage = genotype_data.dosage.copy()
        dosage[0, 0] = np.nan
        g = GenotypeData(
            samples=genotype_data.samples, snps=genotype_data.snps, dosage=dosage,
            snp_metadata=genotype_data.snp_metadata,
            sample_metadata=genotype_data.sample_metadata, source_vcf="test",
        )
        with pytest.raises(ValueError, match="NaN"):
            run_single_snp_gwas(g, phenotype_df, "weight")
