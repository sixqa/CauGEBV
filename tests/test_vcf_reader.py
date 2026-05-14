"""
Tests for VCF reader module.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.io.vcf_reader import (
    GenotypeData,
    VCFReader,
    read_vcf,
    list_vcf_samples,
    is_biallelic_snp,
    genotype_to_dosage,
    calculate_snp_missing_rate,
    calculate_sample_missing_rate,
    calculate_maf,
    build_snp_metadata,
    build_sample_metadata,
    save_genotype_cache,
    load_genotype_cache,
)


# Path to test fixtures
FIXTURES_DIR = Path(__file__).parent / "fixtures"
TOY_VCF = FIXTURES_DIR / "toy_snps.vcf"


class TestGenotypeToDosage:
    """Test genotype string to dosage conversion."""
    
    def test_homozygous_ref(self):
        """Test 0/0 genotype."""
        assert genotype_to_dosage("0/0") == 0.0
        assert genotype_to_dosage("0|0") == 0.0
    
    def test_heterozygous(self):
        """Test 0/1 genotype."""
        assert genotype_to_dosage("0/1") == 1.0
        assert genotype_to_dosage("1/0") == 1.0
        assert genotype_to_dosage("0|1") == 1.0
        assert genotype_to_dosage("1|0") == 1.0
    
    def test_homozygous_alt(self):
        """Test 1/1 genotype."""
        assert genotype_to_dosage("1/1") == 2.0
        assert genotype_to_dosage("1|1") == 2.0
    
    def test_missing(self):
        """Test missing genotypes."""
        assert np.isnan(genotype_to_dosage("./."))
        assert np.isnan(genotype_to_dosage(".|."))
        assert np.isnan(genotype_to_dosage("./1"))
        assert np.isnan(genotype_to_dosage("0/."))
        assert np.isnan(genotype_to_dosage("."))
        assert np.isnan(genotype_to_dosage(None))


class TestIsBiallelicSNP:
    """Test biallelic SNP detection."""
    
    def test_biallelic_snp(self):
        """Test valid biallelic SNPs."""
        assert is_biallelic_snp("A", ["G"]) is True
        assert is_biallelic_snp("C", ["T"]) is True
        assert is_biallelic_snp("a", ["g"]) is True
    
    def test_not_snp_indel(self):
        """Test INDEL detection."""
        assert is_biallelic_snp("A", ["AT"]) is False  # Insertion
        assert is_biallelic_snp("AT", ["A"]) is False  # Deletion
        assert is_biallelic_snp("ATG", ["A"]) is False  # Multi-base deletion
    
    def test_not_biallelic_multiallelic(self):
        """Test multiallelic detection."""
        assert is_biallelic_snp("A", ["G", "C"]) is False
        assert is_biallelic_snp("A", []) is False
    
    def test_invalid_bases(self):
        """Test invalid DNA bases."""
        assert is_biallelic_snp("X", ["G"]) is False
        assert is_biallelic_snp("A", ["Z"]) is False


class TestVCFReading:
    """Test VCF file reading."""
    
    def test_toy_vcf_exists(self):
        """Test that toy VCF file exists."""
        assert TOY_VCF.exists(), f"Toy VCF not found: {TOY_VCF}"
    
    def test_list_vcf_samples(self):
        """Test listing samples from VCF."""
        samples = list_vcf_samples(TOY_VCF)
        assert len(samples) == 4
        assert "Sample_A" in samples
        assert "Sample_B" in samples
        assert "Sample_C" in samples
        assert "Sample_D" in samples
    
    def test_read_vcf_basic(self):
        """Test basic VCF reading."""
        data = read_vcf(TOY_VCF)
        
        # Check type
        assert isinstance(data, GenotypeData)
        
        # Check dimensions
        assert len(data.samples) == 4
        assert data.dosage.shape[0] == 4  # samples
        
        # Check source
        assert "toy_snps.vcf" in data.source_vcf
    
    def test_read_vcf_filters_biallelic_snps(self):
        """Test that only biallelic SNPs are retained."""
        data = read_vcf(TOY_VCF)
        
        # Toy VCF has 8 variants total:
        # - 5 biallelic SNPs (1:1000-1:4000, 1:8000)
        # - 1 INDEL (1:5000), 1 multiallelic (1:6000), 1 deletion (1:7000)

        # Should have 5 biallelic SNPs
        assert data.dosage.shape[1] == 5

        # Check SNP IDs
        expected_snps = ["1:1000", "1:2000", "1:3000", "1:4000", "1:8000"]
        assert data.snps == expected_snps
    
    def test_dosage_encoding(self):
        """Test correct dosage encoding."""
        data = read_vcf(TOY_VCF)
        
        # Sample_A at 1:1000 should be 0/0 -> 0.0
        idx_1000 = data.snps.index("1:1000")
        idx_A = data.samples.index("Sample_A")
        assert data.dosage[idx_A, idx_1000] == 0.0
        
        # Sample_B at 1:1000 should be 0/1 -> 1.0
        idx_B = data.samples.index("Sample_B")
        assert data.dosage[idx_B, idx_1000] == 1.0
        
        # Sample_C at 1:1000 should be 1/1 -> 2.0
        idx_C = data.samples.index("Sample_C")
        assert data.dosage[idx_C, idx_1000] == 2.0
        
        # Sample_D at 1:1000 should be ./. -> nan
        idx_D = data.samples.index("Sample_D")
        assert np.isnan(data.dosage[idx_D, idx_1000])
    
    def test_phased_genotype_encoding(self):
        """Test phased genotype encoding."""
        data = read_vcf(TOY_VCF)
        
        # 1:4000 has phased genotypes
        idx_4000 = data.snps.index("1:4000")
        idx_A = data.samples.index("Sample_A")
        idx_B = data.samples.index("Sample_B")
        
        # Sample_A: 0|1 -> 1.0
        assert data.dosage[idx_A, idx_4000] == 1.0
        
        # Sample_B: 1|0 -> 1.0
        assert data.dosage[idx_B, idx_4000] == 1.0
    
    def test_snp_metadata(self):
        """Test SNP metadata generation."""
        data = read_vcf(TOY_VCF)
        
        # Check columns
        required_cols = [
            'snp_id', 'chr', 'pos', 'ref', 'alt',
            'maf', 'missing_rate', 'is_snp', 'is_biallelic', 'is_biallelic_snp'
        ]
        for col in required_cols:
            assert col in data.snp_metadata.columns
        
        # Check all are biallelic SNPs
        assert all(data.snp_metadata['is_biallelic_snp'])
    
    def test_sample_metadata(self):
        """Test sample metadata generation."""
        data = read_vcf(TOY_VCF)
        
        # Check columns
        assert 'sample_id' in data.sample_metadata.columns
        assert 'missing_rate' in data.sample_metadata.columns
        
        # Check sample IDs match
        assert list(data.sample_metadata['sample_id']) == data.samples
    
    def test_maf_calculation(self):
        """Test MAF calculation."""
        data = read_vcf(TOY_VCF)
        
        # MAF should be between 0 and 0.5
        assert all(data.snp_metadata['maf'] >= 0)
        assert all(data.snp_metadata['maf'] <= 0.5)
        
        # 1:8000 is monomorphic (all 0/0), so MAF should be 0
        # But it's filtered out because it's monomorphic
    
    def test_missing_rate_calculation(self):
        """Test missing rate calculation."""
        data = read_vcf(TOY_VCF)
        
        # SNP missing rate
        # 1:1000 has 1 missing out of 4 samples -> 0.25
        idx_1000 = data.snps.index("1:1000")
        assert data.snp_metadata.loc[idx_1000, 'missing_rate'] == 0.25

        # Sample missing rate
        # Sample_D has 1 missing out of 5 SNPs -> 0.2
        idx_D = data.samples.index("Sample_D")
        assert data.sample_metadata.loc[idx_D, 'missing_rate'] == 0.2
    
    def test_max_variants_limit(self):
        """Test max_variants parameter."""
        data = read_vcf(TOY_VCF, max_variants=2)
        assert data.dosage.shape[1] <= 2
    
    def test_file_not_found(self):
        """Test error on non-existent file."""
        with pytest.raises(FileNotFoundError):
            read_vcf("/nonexistent/path/file.vcf")


class TestQCMetrics:
    """Test QC metric calculations."""
    
    def test_calculate_snp_missing_rate(self):
        """Test SNP missing rate calculation."""
        # 3 samples, 2 SNPs
        # SNP1: 0, 1, nan -> 1/3 missing
        # SNP2: nan, nan, 0 -> 2/3 missing
        dosage = np.array([
            [0.0, np.nan],
            [1.0, np.nan],
            [np.nan, 0.0]
        ])
        
        missing = calculate_snp_missing_rate(dosage)
        assert missing[0] == 1/3
        assert missing[1] == 2/3
    
    def test_calculate_sample_missing_rate(self):
        """Test sample missing rate calculation."""
        # 3 samples, 2 SNPs
        # Sample1: 0, nan -> 1/2 missing
        # Sample2: 1, nan -> 1/2 missing
        # Sample3: nan, 0 -> 1/2 missing
        dosage = np.array([
            [0.0, np.nan],
            [1.0, np.nan],
            [np.nan, 0.0]
        ])
        
        missing = calculate_sample_missing_rate(dosage)
        assert all(m == 0.5 for m in missing)
    
    def test_calculate_maf(self):
        """Test MAF calculation."""
        # SNP1: 0, 0, 1, 1 -> mean=0.5, p=0.25, MAF=0.25
        # SNP2: 0, 0, 0, 1 -> mean=0.25, p=0.125, MAF=0.125
        dosage = np.array([
            [0.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0]
        ])

        maf = calculate_maf(dosage)
        assert maf[0] == 0.25
        assert abs(maf[1] - 0.125) < 1e-10


class TestCache:
    """Test cache functionality."""
    
    def test_save_and_load_cache(self, tmp_path):
        """Test saving and loading cache."""
        # Read original data
        data = read_vcf(TOY_VCF)
        
        # Save to cache
        cache_path = tmp_path / "cache"
        save_genotype_cache(data, cache_path)
        
        # Check cache files exist
        assert (cache_path / "dosage.npz").exists()
        assert (cache_path / "snp_metadata.csv").exists()
        assert (cache_path / "sample_metadata.csv").exists()
        assert (cache_path / "manifest.json").exists()
        
        # Load from cache
        loaded = load_genotype_cache(cache_path)
        
        # Check data integrity
        assert loaded.samples == data.samples
        assert loaded.snps == data.snps
        assert np.allclose(loaded.dosage, data.dosage, equal_nan=True)
        assert loaded.source_vcf == data.source_vcf
        
        # Check metadata
        pd.testing.assert_frame_equal(
            loaded.snp_metadata.reset_index(drop=True).astype(str),
            data.snp_metadata.reset_index(drop=True).astype(str),
        )
        pd.testing.assert_frame_equal(
            loaded.sample_metadata.reset_index(drop=True),
            data.sample_metadata.reset_index(drop=True),
        )
    
    def test_cache_auto_load(self, tmp_path):
        """Test automatic cache loading."""
        # Read and cache data
        data1 = read_vcf(TOY_VCF, cache_path=tmp_path / "cache")
        
        # Read again (should load from cache)
        data2 = read_vcf(TOY_VCF, cache_path=tmp_path / "cache")
        
        # Should be identical
        assert data1.samples == data2.samples
        assert np.allclose(data1.dosage, data2.dosage, equal_nan=True)


class TestVCFReaderClass:
    """Test VCFReader class interface."""
    
    def test_vcf_reader_init(self):
        """Test VCFReader initialization."""
        reader = VCFReader(TOY_VCF)
        assert reader.vcf_path == TOY_VCF
        assert reader.snp_only is True
        assert reader.biallelic_only is True
    
    def test_vcf_reader_init_file_not_found(self):
        """Test VCFReader with non-existent file."""
        with pytest.raises(FileNotFoundError):
            VCFReader("/nonexistent/file.vcf")
    
    def test_vcf_reader_get_sample_list(self):
        """Test VCFReader.get_sample_list."""
        reader = VCFReader(TOY_VCF)
        samples = reader.get_sample_list()
        assert len(samples) == 4
    
    def test_vcf_reader_read(self):
        """Test VCFReader.read."""
        reader = VCFReader(TOY_VCF)
        data = reader.read()
        assert isinstance(data, GenotypeData)
        assert data.dosage.shape[0] == 4
    
    def test_vcf_reader_validate(self):
        """Test VCFReader.validate."""
        reader = VCFReader(TOY_VCF)
        assert reader.validate() is True


class TestQCFiltering:
    """Test QC filtering in read_vcf."""
    
    def test_min_maf_filter(self):
        """Test min_maf filtering."""
        # Read with MAF filter
        data = read_vcf(TOY_VCF, min_maf=0.3)
        
        # All remaining SNPs should have MAF >= 0.3
        assert all(data.snp_metadata['maf'] >= 0.3)
    
    def test_max_snp_missing_filter(self):
        """Test max_snp_missing filtering."""
        # Read with missing rate filter
        data = read_vcf(TOY_VCF, max_snp_missing=0.2)
        
        # All remaining SNPs should have missing_rate <= 0.2
        assert all(data.snp_metadata['missing_rate'] <= 0.2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
