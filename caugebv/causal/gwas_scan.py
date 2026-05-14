"""
Single-SNP GWAS scanner for CauGEBV.

Performs univariate linear regression of phenotype ~ SNP dosage
for each SNP, providing effect estimates and p-values.
"""

import numpy as np
import pandas as pd
from scipy import stats
from ..io.vcf_reader import GenotypeData


def run_single_snp_gwas(
    genotype_data: GenotypeData,
    phenotype: pd.DataFrame,
    trait_name: str,
    min_maf: float = 0.0,
    skip_monomorphic: bool = True,
) -> pd.DataFrame:
    """Run single-SNP GWAS: linear regression of phenotype ~ SNP dosage.

    Args:
        genotype_data: GenotypeData with dosage matrix.
        phenotype: Phenotype DataFrame.
        trait_name: Trait name to analyze.
        min_maf: Minimum MAF to test (lower = skipped).
        skip_monomorphic: If True, skip SNPs where all dosages are identical.

    Returns:
        DataFrame with snp_id, beta, pvalue, maf, n columns.

    Raises:
        ValueError: If dosage contains NaN values.
    """
    if np.isnan(genotype_data.dosage).any():
        raise ValueError(
            "Dosage contains NaN values. Run QC with imputation first."
        )

    # Lazy import to avoid circular dependency
    from ..models.utils import align_phenotype_to_samples, filter_trait_dataframe

    pheno = filter_trait_dataframe(phenotype, trait_name)
    y = align_phenotype_to_samples(pheno, genotype_data.samples)
    valid_mask = ~np.isnan(y)

    if not valid_mask.any():
        raise ValueError("No valid phenotype values.")

    dosage = genotype_data.dosage[valid_mask]
    y = y[valid_mask]
    snp_ids = list(genotype_data.snps)
    n_snps = len(snp_ids)

    results = []
    for i in range(n_snps):
        x = dosage[:, i]

        # Calculate MAF
        p = np.mean(x) / 2.0
        maf = min(p, 1.0 - p)

        # Skip near-monomorphic
        if skip_monomorphic and maf < max(min_maf, 1e-10):
            results.append({
                "snp_id": snp_ids[i], "beta": 0.0, "pvalue": 1.0,
                "maf": maf, "n": len(x),
            })
            continue

        if maf < min_maf:
            results.append({
                "snp_id": snp_ids[i], "beta": np.nan, "pvalue": np.nan,
                "maf": maf, "n": len(x),
            })
            continue

        # Check for invariant sites
        if np.std(x) < 1e-15:
            results.append({
                "snp_id": snp_ids[i], "beta": 0.0, "pvalue": 1.0,
                "maf": maf, "n": len(x),
            })
            continue

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        results.append({
            "snp_id": snp_ids[i],
            "beta": slope,
            "pvalue": p_value,
            "maf": maf,
            "n": len(x),
        })

    return pd.DataFrame(results)
