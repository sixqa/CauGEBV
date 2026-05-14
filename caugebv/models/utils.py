"""
Utility functions for CauGEBV model modules.

Provides shared helpers for sample alignment, ranking, NaN checking,
SNP order validation, and model persistence.
"""

from pathlib import Path
from typing import Union
import joblib
import numpy as np
import pandas as pd


def filter_trait_dataframe(
    phenotype: pd.DataFrame,
    trait_name: str,
    *,
    sample_col: str = "sample_id",
    trait_col: str = "trait_name",
) -> pd.DataFrame:
    """Filter phenotype DataFrame to a single trait.

    Args:
        phenotype: Phenotype DataFrame.
        trait_name: Trait name to filter.
        sample_col: Column name for sample IDs.
        trait_col: Column name for trait names.

    Returns:
        Filtered DataFrame with only the specified trait.
    """
    if trait_col not in phenotype.columns:
        raise ValueError(f"Column '{trait_col}' not in phenotype DataFrame")
    mask = phenotype[trait_col] == trait_name
    if not mask.any():
        available = phenotype[trait_col].unique().tolist()
        raise ValueError(
            f"Trait '{trait_name}' not found. Available: {available}"
        )
    return phenotype[mask].copy()


def align_phenotype_to_samples(
    phenotype: pd.DataFrame,
    sample_ids: list,
    *,
    sample_col: str = "sample_id",
    value_col: str = "trait_value",
) -> np.ndarray:
    """Align phenotype values to the given sample order.

    Args:
        phenotype: Phenotype DataFrame.
        sample_ids: Ordered list of sample IDs.
        sample_col: Column name for sample IDs.
        value_col: Column name for trait values.

    Returns:
        Array of phenotype values aligned to sample_ids, NaN for missing.
    """
    pheno_map = phenotype.set_index(sample_col)[value_col].to_dict()
    return np.array([pheno_map.get(s, np.nan) for s in sample_ids], dtype=float)


def rank_predictions(
    df: pd.DataFrame,
    value_col: str = "prediction",
    ascending: bool = False,
) -> pd.DataFrame:
    """Add rank column to predictions DataFrame (rank 1 = best).

    Args:
        df: DataFrame with prediction values.
        value_col: Column to rank.
        ascending: True for ascending rank (lower = better).

    Returns:
        DataFrame with added 'rank' column.
    """
    df = df.copy()
    df["rank"] = df[value_col].rank(ascending=ascending).astype(int)
    return df


def save_model_joblib(model: object, path: Union[str, Path]) -> None:
    """Save model to disk using joblib.

    Args:
        model: Model object to save.
        path: Output file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model_joblib(path: Union[str, Path]) -> object:
    """Load model from disk using joblib.

    Args:
        path: Path to saved model file.

    Returns:
        Loaded model object.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def check_no_nan_dosage(dosage: np.ndarray, *, context: str = "") -> None:
    """Check that dosage matrix contains no NaN values.

    Args:
        dosage: Genotype dosage matrix.
        context: Optional context string for error messages.

    Raises:
        ValueError: If NaN values found in dosage.
    """
    if np.isnan(dosage).any():
        n_nan = int(np.isnan(dosage).sum())
        msg = f"Dosage contains {n_nan} NaN values"
        if context:
            msg = f"[{context}] {msg}"
        msg += ". Run QC with imputation first."
        raise ValueError(msg)


def check_snp_order(
    snp_ids_a: list,
    snp_ids_b: list,
    *,
    context: str = "",
) -> None:
    """Check that two SNP ID lists match in order.

    Args:
        snp_ids_a: First SNP ID list.
        snp_ids_b: Second SNP ID list.
        context: Optional context string for error message.

    Raises:
        ValueError: If SNP order or identity differs.
    """
    if snp_ids_a != snp_ids_b:
        n_a = len(snp_ids_a)
        n_b = len(snp_ids_b)
        msg = f"SNP order mismatch: list A has {n_a} SNPs, list B has {n_b} SNPs"
        if n_a == n_b:
            n_diff = sum(1 for a, b in zip(snp_ids_a, snp_ids_b) if a != b)
            msg += f", {n_diff} positions differ"
        if context:
            msg = f"[{context}] {msg}"
        raise ValueError(msg)
