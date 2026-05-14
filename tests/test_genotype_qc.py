"""
Tests for genotype QC module.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.io.vcf_reader import GenotypeData
from caugebv.qc.genotype_qc import (
    GenotypeQCConfig,
    GenotypeQCResult,
    filter_snps_by_missing_rate,
    filter_samples_by_missing_rate,
    filter_snps_by_maf,
    impute_dosage,
    run_genotype_qc,
    calculate_snp_missing_rate,
    calculate_sample_missing_rate,
    calculate_maf,
)


def create_test_genotype_data() -> GenotypeData:
    """Create test GenotypeData with known properties."""
    # 4 samples, 5 SNPs
    # SNP1: 0/0, 0/1, 1/1, ./. (1 missing, MAF ~0.33)
    # SNP2: 0/0, 0/0, 0/0, 0/0 (0 missing, MAF = 0, monomorphic)
    # SNP3: ./., ./., ./., ./. (4 missing, all missing)
    # SNP4: 0/1, 0/1, 0/1, 0/1 (0 missing, MAF = 0.5)
    # SNP5: 0/0, ./., ./., 1/1 (2 missing, MAF ~0.33)
    
    dosage = np.array([
        [0.0, 0.0, np.nan, 1.0, 0.0],  # Sample1
        [1.0, 0.0, np.nan, 1.0, np.nan],  # Sample2
        [2.0, 0.0, np.nan, 1.0, np.nan],  # Sample3
        [np.nan, 0.0, np.nan, 1.0, 2.0],  # Sample4
    ])
    
    samples = ["S1", "S2", "S3", "S4"]
    snps = ["SNP1", "SNP2", "SNP3", "SNP4", "SNP5"]
    
    snp_metadata = pd.DataFrame({
        'snp_id': snps,
        'chr': ['1'] * 5,
        'pos': [1000, 2000, 3000, 4000, 5000],
        'ref': ['A', 'C', 'G', 'T', 'A'],
        'alt': ['G', 'T', 'A', 'C', 'G'],
    })
    
    sample_metadata = pd.DataFrame({
        'sample_id': samples,
    })
    
    return GenotypeData(
        samples=samples,
        snps=snps,
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf="test.vcf",
    )


class TestCalculateMissingRate:
    """Test missing rate calculations."""
    
    def test_calculate_snp_missing_rate(self):
        """Test SNP missing rate calculation."""
        data = create_test_genotype_data()
        missing_rates = calculate_snp_missing_rate(data.dosage)
        
        # Expected: [0.25, 0.0, 1.0, 0.0, 0.5]
        assert len(missing_rates) == 5
        assert missing_rates[0] == 0.25  # SNP1: 1/4 missing
        assert missing_rates[1] == 0.0   # SNP2: 0/4 missing
        assert missing_rates[2] == 1.0   # SNP3: 4/4 missing
        assert missing_rates[3] == 0.0   # SNP4: 0/4 missing
        assert missing_rates[4] == 0.5   # SNP5: 2/4 missing
    
    def test_calculate_sample_missing_rate(self):
        """Test sample missing rate calculation."""
        data = create_test_genotype_data()
        missing_rates = calculate_sample_missing_rate(data.dosage)
        
        # Expected: [0.2, 0.4, 0.4, 0.4]
        assert len(missing_rates) == 4
        assert missing_rates[0] == 0.2   # S1: 1/5 missing
        assert missing_rates[1] == 0.4   # S2: 2/5 missing
        assert missing_rates[2] == 0.4   # S3: 2/5 missing
        assert missing_rates[3] == 0.4   # S4: 2/5 missing


class TestCalculateMAF:
    """Test MAF calculation."""
    
    def test_calculate_maf(self):
        """Test MAF calculation."""
        data = create_test_genotype_data()
        maf = calculate_maf(data.dosage)
        
        assert len(maf) == 5
        # SNP1: 0,1,2,NaN -> mean=1, p=0.5, MAF=0.5
        assert abs(maf[0] - 0.5) < 1e-10
        # SNP2: all 0 -> MAF=0
        assert maf[1] == 0.0
        # SNP3: all NaN -> MAF=0
        assert maf[2] == 0.0
        # SNP4: all 1 -> mean=1, p=0.5, MAF=0.5
        assert abs(maf[3] - 0.5) < 1e-10
        # SNP5: 0,NaN,NaN,2 -> mean=1, p=0.5, MAF=0.5
        assert abs(maf[4] - 0.5) < 1e-10
    
    def test_maf_range(self):
        """Test that MAF is always in [0, 0.5]."""
        data = create_test_genotype_data()
        maf = calculate_maf(data.dosage)
        
        assert all(maf >= 0)
        assert all(maf <= 0.5)


class TestFilterSNPsByMissingRate:
    """Test SNP missing rate filtering."""
    
    def test_filter_snps_by_missing_rate(self):
        """Test filtering SNPs by missing rate."""
        data = create_test_genotype_data()
        filtered = filter_snps_by_missing_rate(data, max_missing=0.3)
        
        # Should keep SNPs with missing rate <= 0.3: SNP1 (0.25), SNP2 (0.0), SNP4 (0.0)
        assert len(filtered.snps) == 3
        assert "SNP1" in filtered.snps
        assert "SNP2" in filtered.snps
        assert "SNP3" not in filtered.snps  # 1.0 missing
        assert "SNP4" in filtered.snps
        assert "SNP5" not in filtered.snps  # 0.5 missing
    
    def test_filter_all_snps(self):
        """Test that filter removes all SNPs when threshold is 0."""
        data = create_test_genotype_data()
        filtered = filter_snps_by_missing_rate(data, max_missing=0.0)
        
        # Only SNP2 and SNP4 have 0 missing
        assert len(filtered.snps) == 2


class TestFilterSamplesByMissingRate:
    """Test sample missing rate filtering."""
    
    def test_filter_samples_by_missing_rate(self):
        """Test filtering samples by missing rate."""
        data = create_test_genotype_data()
        filtered = filter_samples_by_missing_rate(data, max_missing=0.3)
        
        # Should keep samples with missing rate <= 0.3: S1 (0.2)
        assert len(filtered.samples) == 1
        assert "S1" in filtered.samples
        assert "S2" not in filtered.samples
        assert "S3" not in filtered.samples
        assert "S4" not in filtered.samples


class TestFilterSNPsByMAF:
    """Test MAF filtering."""
    
    def test_filter_snps_by_maf(self):
        """Test filtering SNPs by MAF."""
        data = create_test_genotype_data()
        filtered = filter_snps_by_maf(data, min_maf=0.1)
        
        # Should keep SNPs with MAF >= 0.1: SNP1 (0.5), SNP4 (0.5), SNP5 (0.5)
        assert len(filtered.snps) == 3
        assert "SNP1" in filtered.snps
        assert "SNP2" not in filtered.snps  # MAF = 0
        assert "SNP3" not in filtered.snps  # MAF = 0
        assert "SNP4" in filtered.snps
        assert "SNP5" in filtered.snps


class TestImputeDosage:
    """Test dosage imputation."""
    
    def test_impute_mean(self):
        """Test mean imputation."""
        data = create_test_genotype_data()
        imputed = impute_dosage(data, method="mean")
        
        # Check that there are no NaN values
        assert not np.isnan(imputed.dosage).any()
        
        # Check SNP1: mean of [0,1,2] = 1, so NaN should become 1
        assert imputed.dosage[3, 0] == 1.0
    
    def test_impute_mode(self):
        """Test mode imputation."""
        data = create_test_genotype_data()
        imputed = impute_dosage(data, method="mode")
        
        # Check that there are no NaN values
        assert not np.isnan(imputed.dosage).any()
    
    def test_impute_none(self):
        """Test that method='none' preserves NaN."""
        data = create_test_genotype_data()
        imputed = impute_dosage(data, method="none")
        
        # Check that NaN values are preserved
        assert np.isnan(imputed.dosage).sum() == np.isnan(data.dosage).sum()


class TestRunGenotypeQC:
    """Test complete genotype QC pipeline."""
    
    def test_run_genotype_qc(self):
        """Test complete QC pipeline."""
        data = create_test_genotype_data()
        config = GenotypeQCConfig(
            max_snp_missing=0.3,
            max_sample_missing=0.5,
            min_maf=0.1,
            imputation_method="mean",
        )
        
        result = run_genotype_qc(data, config)
        
        # Check result type
        assert isinstance(result, GenotypeQCResult)
        
        # Check genotype data
        assert isinstance(result.genotype_data, GenotypeData)
        
        # Check QC report
        assert "input" in result.qc_report
        assert "output" in result.qc_report
        assert "filters" in result.qc_report
        
        # Check that dimensions are consistent
        n_samples = len(result.genotype_data.samples)
        n_snps = len(result.genotype_data.snps)
        assert result.genotype_data.dosage.shape == (n_samples, n_snps)
        assert len(result.genotype_data.snp_metadata) == n_snps
        assert len(result.genotype_data.sample_metadata) == n_samples
    
    def test_qc_report_contents(self):
        """Test that QC report has expected content."""
        data = create_test_genotype_data()
        config = GenotypeQCConfig()
        
        result = run_genotype_qc(data, config)
        
        # Check input counts
        assert result.qc_report["input"]["n_samples"] == 4
        assert result.qc_report["input"]["n_snps"] == 5
        
        # Check filters are recorded
        filter_steps = [f["step"] for f in result.qc_report["filters"]]
        assert "snp_missing_rate" in filter_steps
        assert "sample_missing_rate" in filter_steps
        assert "maf" in filter_steps
        
        # Check imputation is recorded
        assert "imputation" in result.qc_report


class TestGenotypeQCConfig:
    """Test GenotypeQCConfig validation."""
    
    def test_valid_config(self):
        """Test valid configuration."""
        config = GenotypeQCConfig(
            max_snp_missing=0.2,
            max_sample_missing=0.2,
            min_maf=0.01,
            imputation_method="mean",
        )
        assert config.max_snp_missing == 0.2
    
    def test_invalid_max_snp_missing(self):
        """Test invalid max_snp_missing."""
        with pytest.raises(ValueError):
            GenotypeQCConfig(max_snp_missing=1.5)
    
    def test_invalid_min_maf(self):
        """Test invalid min_maf."""
        with pytest.raises(ValueError):
            GenotypeQCConfig(min_maf=0.6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
