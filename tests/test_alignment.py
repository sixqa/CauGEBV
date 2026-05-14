"""
Tests for sample alignment module.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.io.vcf_reader import GenotypeData
from caugebv.qc.alignment import (
    AlignedDataset,
    align_genotype_phenotype_covariates,
)


def create_test_genotype_data() -> GenotypeData:
    """Create test GenotypeData with 4 samples."""
    dosage = np.array([
        [0.0, 1.0, 2.0],
        [1.0, 0.0, 1.0],
        [2.0, 1.0, 0.0],
        [0.0, 2.0, 1.0],
    ])
    
    samples = ["S1", "S2", "S3", "S4"]
    snps = ["SNP1", "SNP2", "SNP3"]
    
    snp_metadata = pd.DataFrame({
        'snp_id': snps,
        'chr': ['1'] * 3,
        'pos': [1000, 2000, 3000],
        'ref': ['A', 'C', 'G'],
        'alt': ['G', 'T', 'A'],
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


def create_test_phenotype() -> pd.DataFrame:
    """Create test phenotype with 5 samples (S1-S4 + S5)."""
    return pd.DataFrame({
        'sample_id': ['S1', 'S2', 'S3', 'S4', 'S5'],
        'trait_name': ['weight'] * 5,
        'trait_value': [10.5, 12.1, 9.8, 13.2, 11.0],
    })


def create_test_covariates() -> pd.DataFrame:
    """Create test covariates with 5 samples (S1-S4 + S6)."""
    return pd.DataFrame({
        'sample_id': ['S1', 'S2', 'S3', 'S4', 'S6'],
        'family_id': ['F1', 'F1', 'F2', 'F2', 'F3'],
        'sex': ['F', 'M', 'F', 'M', 'F'],
    })


class TestAlignGenotypePhenotypeCovariates:
    """Test alignment of genotype, phenotype, and covariates."""
    
    def test_basic_alignment(self):
        """Test basic alignment with all three datasets."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        covariates = create_test_covariates()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            covariates=covariates,
        )
        
        # Check result type
        assert isinstance(aligned, AlignedDataset)
        
        # Common samples should be S1-S4
        assert aligned.sample_ids == ['S1', 'S2', 'S3', 'S4']
        assert len(aligned.sample_ids) == 4
    
    def test_alignment_without_covariates(self):
        """Test alignment without covariates."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            covariates=None,
        )
        
        # Common samples should be S1-S4
        assert aligned.sample_ids == ['S1', 'S2', 'S3', 'S4']
    
    def test_genotype_dosage_order(self):
        """Test that genotype dosage row order matches sample_ids."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
        )
        
        # Check that dosage rows are in correct order
        assert aligned.genotype_data.samples == aligned.sample_ids
        
        # Check dosage values for S1 (first row)
        np.testing.assert_array_equal(
            aligned.genotype_data.dosage[0],
            np.array([0.0, 1.0, 2.0])
        )
    
    def test_phenotype_order(self):
        """Test that phenotype rows match sample_ids order."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
        )
        
        # Check that phenotype sample_ids match aligned order
        assert list(aligned.phenotype['sample_id']) == aligned.sample_ids
    
    def test_covariates_order(self):
        """Test that covariates rows match sample_ids order."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        covariates = create_test_covariates()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            covariates=covariates,
        )
        
        # Check that covariates sample_ids match aligned order
        assert list(aligned.covariates['sample_id']) == aligned.sample_ids
    
    def test_trait_filtering(self):
        """Test filtering phenotype by trait name."""
        genotype = create_test_genotype_data()
        phenotype = pd.DataFrame({
            'sample_id': ['S1', 'S1', 'S2', 'S2', 'S3', 'S3', 'S4', 'S4'],
            'trait_name': ['weight', 'height'] * 4,
            'trait_value': [10.5, 100.0, 12.1, 110.0, 9.8, 95.0, 13.2, 120.0],
        })
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            trait_name='weight',
        )
        
        # Should only have weight trait
        assert all(aligned.phenotype['trait_name'] == 'weight')
        assert len(aligned.phenotype) == 4
    
    def test_alignment_report(self):
        """Test that alignment report is generated correctly."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        covariates = create_test_covariates()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            covariates=covariates,
        )
        
        report = aligned.alignment_report
        
        # Check input counts
        assert report['input']['n_genotype_samples'] == 4
        assert report['input']['n_phenotype_samples'] == 5
        assert report['input']['n_covariate_samples'] == 5
        
        # Check output counts
        assert report['output']['n_common_samples'] == 4
        assert 'S5' in report['output']['phenotype_only_samples']
        assert 'S6' in report['output']['covariate_only_samples']
        
        # Check sample counts
        assert report['sample_counts']['phenotype_only'] == 1
        assert report['sample_counts']['covariate_only'] == 1
    
    def test_no_common_samples_error(self):
        """Test that error is raised when no common samples."""
        genotype = create_test_genotype_data()
        phenotype = pd.DataFrame({
            'sample_id': ['S10', 'S11', 'S12'],
            'trait_name': ['weight'] * 3,
            'trait_value': [10.0, 11.0, 12.0],
        })
        
        with pytest.raises(ValueError) as exc_info:
            align_genotype_phenotype_covariates(
                genotype_data=genotype,
                phenotype=phenotype,
            )
        
        assert "No common samples found" in str(exc_info.value)
    
    def test_genotype_metadata_alignment(self):
        """Test that genotype sample_metadata is aligned."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
        )
        
        # Check that sample_metadata has correct number of rows
        assert len(aligned.genotype_data.sample_metadata) == 4
        
        # Check that sample_metadata sample_ids match
        assert list(aligned.genotype_data.sample_metadata['sample_id']) == aligned.sample_ids


class TestAlignedDataset:
    """Test AlignedDataset dataclass."""
    
    def test_aligned_dataset_creation(self):
        """Test creating AlignedDataset."""
        genotype = create_test_genotype_data()
        phenotype = create_test_phenotype()
        covariates = create_test_covariates()
        
        aligned = align_genotype_phenotype_covariates(
            genotype_data=genotype,
            phenotype=phenotype,
            covariates=covariates,
        )
        
        # Check all attributes exist
        assert hasattr(aligned, 'genotype_data')
        assert hasattr(aligned, 'phenotype')
        assert hasattr(aligned, 'covariates')
        assert hasattr(aligned, 'sample_ids')
        assert hasattr(aligned, 'alignment_report')


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
