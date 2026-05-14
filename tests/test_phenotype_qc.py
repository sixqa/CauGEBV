"""
Tests for phenotype QC module.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.qc.phenotype_qc import (
    PhenotypeQCConfig,
    PhenotypeQCResult,
    read_phenotype,
    validate_phenotype_schema,
    run_phenotype_qc,
    detect_outliers_iqr,
    detect_outliers_zscore,
)


# Path to test fixtures
FIXTURES_DIR = Path(__file__).parent / "fixtures"
TOY_PHENOTYPE = FIXTURES_DIR / "toy_phenotype.csv"


def create_test_phenotype_df() -> pd.DataFrame:
    """Create test phenotype DataFrame."""
    return pd.DataFrame({
        'sample_id': ['S1', 'S2', 'S3', 'S4', 'S5'],
        'trait_name': ['weight', 'weight', 'weight', 'weight', 'weight'],
        'trait_value': [10.5, 12.1, np.nan, 100.0, 11.0],  # S3 missing, S4 outlier
        'unit': ['g', 'g', 'g', 'g', 'g'],
    })


class TestReadPhenotype:
    """Test phenotype file reading."""
    
    def test_toy_phenotype_exists(self):
        """Test that toy phenotype file exists."""
        assert TOY_PHENOTYPE.exists(), f"Toy phenotype not found: {TOY_PHENOTYPE}"
    
    def test_read_phenotype(self):
        """Test reading phenotype CSV."""
        df = read_phenotype(TOY_PHENOTYPE)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5
        assert 'sample_id' in df.columns
        assert 'trait_name' in df.columns
        assert 'trait_value' in df.columns
    
    def test_read_phenotype_file_not_found(self):
        """Test error on non-existent file."""
        with pytest.raises(FileNotFoundError):
            read_phenotype("/nonexistent/file.csv")


class TestValidatePhenotypeSchema:
    """Test phenotype schema validation."""
    
    def test_valid_schema(self):
        """Test valid schema passes."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig()
        # Should not raise
        validate_phenotype_schema(df, config)
    
    def test_missing_required_column(self):
        """Test error on missing required column."""
        df = pd.DataFrame({'sample_id': ['S1']})
        config = PhenotypeQCConfig()
        with pytest.raises(ValueError):
            validate_phenotype_schema(df, config)
    
    def test_non_numeric_trait_value(self):
        """Test error on non-numeric trait_value."""
        df = pd.DataFrame({
            'sample_id': ['S1'],
            'trait_name': ['weight'],
            'trait_value': ['not_a_number'],
        })
        config = PhenotypeQCConfig()
        with pytest.raises(ValueError):
            validate_phenotype_schema(df, config)


class TestDetectOutliers:
    """Test outlier detection methods."""
    
    def test_detect_outliers_iqr(self):
        """Test IQR outlier detection."""
        values = np.array([1, 2, 3, 4, 5, 100])  # 100 is outlier
        outliers = detect_outliers_iqr(values)
        
        assert len(outliers) == 6
        assert not outliers[0]
        assert not outliers[1]
        assert not outliers[2]
        assert not outliers[3]
        assert not outliers[4]
        assert outliers[5]  # 100 is outlier
    
    def test_detect_outliers_zscore(self):
        """Test z-score outlier detection."""
        values = np.array([1, 2, 3, 4, 5, 100])  # 100 is outlier
        outliers = detect_outliers_zscore(values, threshold=2.0)

        assert len(outliers) == 6
        assert outliers[5]  # 100 is outlier


class TestRunPhenotypeQC:
    """Test complete phenotype QC pipeline."""
    
    def test_run_phenotype_qc(self):
        """Test complete QC pipeline."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig()
        
        result = run_phenotype_qc(df, config)
        
        # Check result type
        assert isinstance(result, PhenotypeQCResult)
        assert isinstance(result.phenotype, pd.DataFrame)
        assert isinstance(result.phenotype_qc_summary, pd.DataFrame)
        assert isinstance(result.qc_report, dict)
    
    def test_missing_values_removed(self):
        """Test that missing values are removed."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(remove_missing=True)
        
        result = run_phenotype_qc(df, config)
        
        # S3 has missing value, should be removed
        assert 'S3' not in result.phenotype['sample_id'].values
        assert len(result.phenotype) == 4
    
    def test_missing_values_kept(self):
        """Test that missing values can be kept."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(remove_missing=False)
        
        result = run_phenotype_qc(df, config)
        
        # S3 should still be present
        assert len(result.phenotype) == 5
    
    def test_duplicates_handled(self):
        """Test duplicate handling."""
        df = pd.DataFrame({
            'sample_id': ['S1', 'S1', 'S2'],
            'trait_name': ['weight', 'weight', 'weight'],
            'trait_value': [10.0, 11.0, 12.0],
        })
        config = PhenotypeQCConfig(remove_duplicates=True)
        
        result = run_phenotype_qc(df, config)
        
        # Should have only one S1
        assert len(result.phenotype) == 2
        assert result.phenotype['sample_id'].value_counts()['S1'] == 1
    
    def test_outlier_detection_iqr(self):
        """Test IQR outlier detection in QC."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(
            outlier_method="iqr",
            remove_missing=True,
        )
        
        result = run_phenotype_qc(df, config)
        
        # Check that outlier column was added
        assert 'weight_is_outlier' in result.phenotype.columns
    
    def test_outlier_detection_zscore(self):
        """Test z-score outlier detection in QC."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(
            outlier_method="zscore",
            outlier_threshold=2.0,
            remove_missing=True,
        )
        
        result = run_phenotype_qc(df, config)
        
        # Check that outlier column was added
        assert 'weight_is_outlier' in result.phenotype.columns
    
    def test_outlier_detection_none(self):
        """Test that outlier_method='none' skips detection."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(outlier_method="none")
        
        result = run_phenotype_qc(df, config)
        
        # No outlier columns should be added
        outlier_cols = [c for c in result.phenotype.columns if 'outlier' in c]
        assert len(outlier_cols) == 0
    
    def test_qc_report_contents(self):
        """Test that QC report has expected content."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig()
        
        result = run_phenotype_qc(df, config)
        
        # Check input counts
        assert result.qc_report["input"]["n_records"] == 5
        
        # Check processing steps
        steps = [p["step"] for p in result.qc_report["processing"]]
        assert "missing_values" in steps
        assert "duplicates" in steps
        assert "outlier_detection" in steps
        
        # Check output counts
        assert "n_records" in result.qc_report["output"]
        assert "n_samples" in result.qc_report["output"]
        assert "n_traits" in result.qc_report["output"]


class TestPhenotypeQCSummary:
    """Test phenotype QC summary generation."""
    
    def test_summary_contents(self):
        """Test that summary has expected columns."""
        df = create_test_phenotype_df()
        config = PhenotypeQCConfig(remove_missing=True)
        
        result = run_phenotype_qc(df, config)
        
        # Check summary columns
        expected_cols = ['trait', 'n_samples', 'n_missing', 'mean', 'std', 'min', 'max', 'outliers']
        for col in expected_cols:
            assert col in result.phenotype_qc_summary.columns


class TestPhenotypeQCConfig:
    """Test PhenotypeQCConfig validation."""
    
    def test_valid_config(self):
        """Test valid configuration."""
        config = PhenotypeQCConfig(
            sample_col="sample_id",
            trait_col="trait",
            value_col="value",
            outlier_method="iqr",
        )
        assert config.sample_col == "sample_id"
    
    def test_invalid_outlier_method(self):
        """Test invalid outlier_method."""
        with pytest.raises(ValueError):
            PhenotypeQCConfig(outlier_method="invalid")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
