"""
Phenotype Quality Control module for CauGEBV.

Provides QC functions for phenotype data including:
- Schema validation
- Missing value handling
- Duplicate detection
- Outlier detection
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
import warnings
import numpy as np
import pandas as pd


@dataclass
class PhenotypeQCConfig:
    """Configuration for phenotype QC."""
    sample_col: str = "sample_id"
    trait_col: str = "trait_name"
    value_col: str = "trait_value"
    remove_missing: bool = True
    remove_duplicates: bool = True
    outlier_method: Literal["iqr", "zscore", "none"] = "iqr"
    outlier_threshold: float = 3.0
    
    def __post_init__(self):
        """Validate configuration."""
        if self.outlier_method not in ("iqr", "zscore", "none"):
            raise ValueError(f"outlier_method must be 'iqr', 'zscore', or 'none', got {self.outlier_method}")


@dataclass
class PhenotypeQCResult:
    """Result of phenotype QC."""
    phenotype: pd.DataFrame
    phenotype_qc_summary: pd.DataFrame
    qc_report: dict[str, Any]


def read_phenotype(path: str | Path) -> pd.DataFrame:
    """
    Read phenotype data from CSV file.
    
    Args:
        path: Path to phenotype CSV file
        
    Returns:
        DataFrame with phenotype data
        
    Raises:
        FileNotFoundError: If file not found
        pd.errors.EmptyDataError: If file is empty
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Phenotype file not found: {path}")
    
    df = pd.read_csv(path)
    return df


def validate_phenotype_schema(
    phenotype: pd.DataFrame,
    config: PhenotypeQCConfig,
) -> None:
    """
    Validate phenotype DataFrame schema.
    
    Args:
        phenotype: Phenotype DataFrame
        config: QC configuration
        
    Raises:
        ValueError: If required columns are missing
    """
    required_cols = [config.sample_col, config.trait_col, config.value_col]
    missing_cols = [col for col in required_cols if col not in phenotype.columns]
    
    if missing_cols:
        raise ValueError(
            f"Phenotype DataFrame missing required columns: {missing_cols}. "
            f"Available columns: {list(phenotype.columns)}"
        )
    
    # Check if trait_value can be converted to numeric
    try:
        pd.to_numeric(phenotype[config.value_col], errors='raise')
    except ValueError as e:
        raise ValueError(
            f"Column '{config.value_col}' contains non-numeric values: {e}"
        )


def detect_outliers_iqr(values: np.ndarray, k: float = 1.5) -> np.ndarray:
    """
    Detect outliers using IQR method.
    
    Args:
        values: Array of values
        k: IQR multiplier (default 1.5)
        
    Returns:
        Boolean array indicating outliers
    """
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    
    return (values < lower_bound) | (values > upper_bound)


def detect_outliers_zscore(values: np.ndarray, threshold: float = 3.0) -> np.ndarray:
    """
    Detect outliers using z-score method.
    
    Args:
        values: Array of values
        threshold: Z-score threshold
        
    Returns:
        Boolean array indicating outliers
    """
    z_scores = np.abs((values - np.mean(values)) / np.std(values))
    return z_scores > threshold


def run_phenotype_qc(
    phenotype: pd.DataFrame,
    config: Optional[PhenotypeQCConfig] = None,
) -> PhenotypeQCResult:
    """
    Run complete phenotype QC pipeline.
    
    Args:
        phenotype: Phenotype DataFrame
        config: QC configuration (uses defaults if None)
        
    Returns:
        PhenotypeQCResult with QC'd data and reports
    """
    if config is None:
        config = PhenotypeQCConfig()
    
    # Validate schema
    validate_phenotype_schema(phenotype, config)
    
    # Make a copy to avoid modifying input
    df = phenotype.copy()
    
    # Convert trait_value to numeric
    df[config.value_col] = pd.to_numeric(df[config.value_col], errors='coerce')
    
    # Record initial state
    n_samples_before = len(df)
    n_traits = df[config.trait_col].nunique()
    
    qc_report = {
        "input": {
            "n_records": n_samples_before,
            "n_traits": n_traits,
        },
        "processing": [],
    }
    
    # Step 1: Handle missing values
    n_missing_before = df[config.value_col].isna().sum()
    
    if config.remove_missing:
        df = df.dropna(subset=[config.value_col])
        n_missing_removed = n_missing_before
    else:
        n_missing_removed = 0
    
    qc_report["processing"].append({
        "step": "missing_values",
        "n_missing": n_missing_before,
        "n_removed": n_missing_removed,
    })
    
    # Step 2: Handle duplicates
    duplicate_mask = df.duplicated(subset=[config.sample_col, config.trait_col], keep='first')
    n_duplicates = duplicate_mask.sum()
    
    if config.remove_duplicates and n_duplicates > 0:
        df = df[~duplicate_mask]
    
    qc_report["processing"].append({
        "step": "duplicates",
        "n_duplicates": int(n_duplicates),
        "removed": config.remove_duplicates,
    })
    
    # Step 3: Outlier detection
    outlier_counts = {}
    
    if config.outlier_method != "none":
        # Detect outliers per trait
        for trait in df[config.trait_col].unique():
            trait_mask = df[config.trait_col] == trait
            trait_values = df.loc[trait_mask, config.value_col].values
            
            if config.outlier_method == "iqr":
                outlier_mask = detect_outliers_iqr(trait_values)
            else:  # zscore
                outlier_mask = detect_outliers_zscore(trait_values, config.outlier_threshold)
            
            outlier_counts[trait] = int(outlier_mask.sum())
            
            # Add outlier flag column
            outlier_col = f"{trait}_is_outlier"
            if outlier_col not in df.columns:
                df[outlier_col] = False
            df.loc[trait_mask, outlier_col] = outlier_mask
    
    qc_report["processing"].append({
        "step": "outlier_detection",
        "method": config.outlier_method,
        "outlier_counts": outlier_counts,
    })
    
    # Final counts
    qc_report["output"] = {
        "n_records": len(df),
        "n_samples": df[config.sample_col].nunique(),
        "n_traits": df[config.trait_col].nunique(),
    }
    
    # Generate QC summary
    summary_data = []
    for trait in df[config.trait_col].unique():
        trait_df = df[df[config.trait_col] == trait]
        values = trait_df[config.value_col].values
        
        summary_data.append({
            'trait': trait,
            'n_samples': len(trait_df),
            'n_missing': int(trait_df[config.value_col].isna().sum()),
            'mean': float(np.mean(values)) if len(values) > 0 else np.nan,
            'std': float(np.std(values)) if len(values) > 0 else np.nan,
            'min': float(np.min(values)) if len(values) > 0 else np.nan,
            'max': float(np.max(values)) if len(values) > 0 else np.nan,
            'outliers': outlier_counts.get(trait, 0),
        })
    
    phenotype_qc_summary = pd.DataFrame(summary_data)
    
    return PhenotypeQCResult(
        phenotype=df,
        phenotype_qc_summary=phenotype_qc_summary,
        qc_report=qc_report,
    )


# Legacy class for backward compatibility
class PhenotypeQC:
    """
    Quality control for phenotype data (legacy interface).
    
    Use run_phenotype_qc() function instead for new code.
    """
    
    def __init__(
        self,
        remove_outliers: bool = True,
        outlier_method: str = "iqr",
        outlier_threshold: float = 3.0,
    ):
        """Initialize phenotype QC parameters."""
        self.remove_outliers = remove_outliers
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
    
    def load_phenotype(self, path: Path) -> pd.DataFrame:
        """Load phenotype data from CSV."""
        return read_phenotype(path)
    
    def check_missing(self, df: pd.DataFrame) -> pd.Series:
        """Check for missing values."""
        return df.isnull().sum()
    
    def detect_outliers(self, values: np.ndarray) -> np.ndarray:
        """Detect outlier values."""
        if self.outlier_method == "iqr":
            return detect_outliers_iqr(values)
        else:
            return detect_outliers_zscore(values, self.outlier_threshold)
