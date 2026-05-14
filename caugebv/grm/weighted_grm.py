"""
Weighted Genomic Relationship Matrix for CauGEBV.

Computes: G_w = Z W Z' / [2 * sum(w_i * p_i * (1 - p_i))]
where W = diag(weights) and Z is centered genotype.
"""

import numpy as np
from .vanraden import calculate_allele_frequencies


def calculate_weighted_grm(
    dosage: np.ndarray,
    weights: np.ndarray,
    allele_frequencies: np.ndarray | None = None,
) -> np.ndarray:
    """Calculate weighted GRM with SNP-specific weights.

    Args:
        dosage: Dosage matrix (n_samples x n_snps), values 0/1/2.
        weights: SNP weight vector, shape (n_snps,). Must be non-negative.
        allele_frequencies: Pre-computed allele frequencies (optional).

    Returns:
        Weighted GRM matrix, shape (n_samples x n_samples).

    Raises:
        ValueError: If weights length != n_snps or contains negative values.
    """
    n_samples, n_snps = dosage.shape

    if len(weights) != n_snps:
        raise ValueError(
            f"weights length ({len(weights)}) != n_snps ({n_snps})"
        )
    if np.any(weights < 0):
        raise ValueError("weights must be non-negative")

    if allele_frequencies is None:
        allele_frequencies = calculate_allele_frequencies(dosage)

    # Center genotype matrix
    Z = dosage - 2.0 * allele_frequencies[np.newaxis, :]

    # Apply weights: Z_weighted = Z * sqrt(w)
    w_sqrt = np.sqrt(np.maximum(weights, 0.0))
    Z_weighted = Z * w_sqrt[np.newaxis, :]

    # Denominator: 2 * sum(w_i * p_i * (1 - p_i))
    p = np.clip(allele_frequencies, 1e-10, 1.0 - 1e-10)
    denominator = 2.0 * np.sum(weights * p * (1.0 - p))

    if denominator < 1e-15:
        raise ValueError("Denominator near zero; check weights and dosage.")

    G = (Z_weighted @ Z_weighted.T) / denominator
    return G
