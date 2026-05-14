"""
VanRaden Genomic Relationship Matrix (GRM) calculation for CauGEBV.

Implements VanRaden (2008) method 1:
    G = Z Z' / [2 * sum(p_i * (1 - p_i))]
where Z = W - 2p is the centered genotype matrix.
"""

import numpy as np


def calculate_allele_frequencies(dosage: np.ndarray) -> np.ndarray:
    """Calculate allele frequencies from dosage matrix.

    p = mean(dosage) / 2 (minor allele frequency).

    Args:
        dosage: Dosage matrix (n_samples x n_snps), values 0/1/2.

    Returns:
        Array of allele frequencies per SNP, shape (n_snps,).
    """
    p = np.mean(dosage, axis=0) / 2.0
    # Clip to avoid boundary issues
    p = np.clip(p, 0.0, 1.0)
    return p


def calculate_vanraden_grm(
    dosage: np.ndarray,
    allele_frequencies: np.ndarray | None = None,
    center: bool = True,
) -> np.ndarray:
    """Calculate VanRaden G matrix from genotype dosage.

    G = Z Z' / [2 * sum(p_i * (1 - p_i))]

    Args:
        dosage: Dosage matrix (n_samples x n_snps), values 0/1/2.
        allele_frequencies: Pre-computed allele frequencies (optional).
        center: If True, center dosage by 2p. If False, assume already centered.

    Returns:
        G matrix, shape (n_samples x n_samples).
    """
    if dosage.ndim != 2:
        raise ValueError(f"dosage must be 2D, got shape {dosage.shape}")

    if center:
        if allele_frequencies is None:
            allele_frequencies = calculate_allele_frequencies(dosage)
        Z = dosage - 2.0 * allele_frequencies[np.newaxis, :]
    else:
        Z = dosage

    p = allele_frequencies if allele_frequencies is not None else calculate_allele_frequencies(dosage)

    # Denominator: 2 * sum(p * (1-p))
    p = np.clip(p, 1e-10, 1.0 - 1e-10)  # Avoid division by zero
    denominator = 2.0 * np.sum(p * (1.0 - p))

    if denominator < 1e-15:
        raise ValueError("Denominator is near zero. Check dosage data.")

    G = (Z @ Z.T) / denominator
    return G


def validate_grm(grm: np.ndarray) -> dict[str, float | bool]:
    """Validate GRM properties.

    Args:
        grm: Genomic relationship matrix (n x n).

    Returns:
        Dictionary of diagnostic values.
    """
    n = grm.shape[0]
    is_square = grm.shape[0] == grm.shape[1]
    is_symmetric = bool(np.allclose(grm, grm.T, atol=1e-8))

    diag = np.diag(grm)

    return {
        "n_samples": n,
        "is_square": is_square,
        "is_symmetric": is_symmetric,
        "min_diag": float(np.min(diag)),
        "max_diag": float(np.max(diag)),
        "mean_diag": float(np.mean(diag)),
        "min_value": float(np.min(grm)),
        "max_value": float(np.max(grm)),
    }
