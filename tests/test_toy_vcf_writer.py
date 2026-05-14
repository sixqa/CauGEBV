"""
Tests for toy SNP VCF writer module.
"""

import numpy as np
import pandas as pd
import pytest

from caugebv.simulation.toy_vcf_writer import write_snp_vcf
from caugebv.io.vcf_reader import read_vcf


class TestWriteSNPVCF:
    """Test SNP VCF writing."""

    @pytest.fixture
    def sample_dosage(self):
        # 5 samples, 4 SNPs
        return np.array([
            [0.0, 0.0, 1.0, np.nan],
            [1.0, 1.0, 0.0, 2.0],
            [2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, np.nan, 1.0],
            [np.nan, 2.0, 1.0, 0.0],
        ])

    @pytest.fixture
    def sample_metadata(self):
        return pd.DataFrame({
            "sample_id": [f"S{i:04d}" for i in range(1, 6)],
            "family_id": ["F001"] * 5,
        })

    @pytest.fixture
    def snp_metadata(self):
        return pd.DataFrame({
            "snp_id": ["chr1_1000_A_G", "chr1_2000_C_T", "chr2_3000_G_A", "chr2_4000_T_C"],
            "chr": ["chr1", "chr1", "chr2", "chr2"],
            "pos": [1000, 2000, 3000, 4000],
            "ref": ["A", "C", "G", "T"],
            "alt": ["G", "T", "A", "C"],
            "maf": [0.3, 0.4, 0.2, 0.1],
        })

    def test_write_vcf_file_exists(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        assert vcf_path.exists()

    def test_vcf_readable_by_reader(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        data = read_vcf(vcf_path)
        assert len(data.samples) == 5
        assert len(data.snps) == 4

    def test_sample_ids_match(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        data = read_vcf(vcf_path)
        assert data.samples == sample_metadata["sample_id"].tolist()

    def test_dosage_encoding_roundtrip(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        data = read_vcf(vcf_path)
        # Compare after reading back (allow NaN equivalence)
        assert np.allclose(
            np.nan_to_num(data.dosage, nan=-999.0),
            np.nan_to_num(sample_dosage, nan=-999.0),
        )

    def test_dosage_shape_error(self, sample_dosage, sample_metadata, tmp_path):
        # Wrong sized snp_metadata
        bad_snp_meta = pd.DataFrame({
            "chr": ["chr1"],
            "pos": [1000],
            "ref": ["A"],
            "alt": ["G"],
        })
        with pytest.raises(ValueError):
            write_snp_vcf(sample_dosage, sample_metadata, bad_snp_meta, tmp_path / "bad.vcf")

    def test_creates_parent_dir(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        nested = tmp_path / "sub" / "deep" / "test.vcf"
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, nested)
        assert vcf_path.exists()

    def test_missing_as_dot_slash(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        content = vcf_path.read_text()
        # S0001 at position 3 (index 3, SNP4) is NaN
        assert "./." in content

    def test_phased_unphased(self, sample_dosage, sample_metadata, snp_metadata, tmp_path):
        vcf_path = write_snp_vcf(sample_dosage, sample_metadata, snp_metadata, tmp_path / "test.vcf")
        content = vcf_path.read_text()
        # Check for unphased separator
        assert "0/1" in content or "0/0" in content
