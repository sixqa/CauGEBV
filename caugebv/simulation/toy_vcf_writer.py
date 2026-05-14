"""
Toy SNP VCF writer module for CauGEBV.

Writes simulated genotype data to standard VCF v4.2 format.
Output VCF files are readable by caugebv.io.vcf_reader.read_vcf()
and compatible with the Q1 QC pipeline.
"""

from pathlib import Path
from typing import Union
import numpy as np
import pandas as pd


def write_snp_vcf(
    dosage: np.ndarray,
    sample_metadata: pd.DataFrame,
    snp_metadata: pd.DataFrame,
    output_vcf: Union[str, Path],
) -> Path:
    """
    Write genotype dosage matrix to standard SNP VCF v4.2 format.

    Dosage encoding:
    - 0.0 -> 0/0 (homozygous reference)
    - 1.0 -> 0/1 (heterozygous)
    - 2.0 -> 1/1 (homozygous alternate)
    - NaN -> ./. (missing)

    Args:
        dosage: Genotype dosage matrix (samples x SNPs).
        sample_metadata: DataFrame with 'sample_id' column.
        snp_metadata: DataFrame with 'chr', 'pos', 'ref', 'alt', 'snp_id' columns.
        output_vcf: Path to output VCF file.

    Returns:
        Path to written VCF file.

    Raises:
        ValueError: If dimensions don't match or required columns missing.
    """
    output_vcf = Path(output_vcf)
    output_vcf.parent.mkdir(parents=True, exist_ok=True)

    sample_ids = sample_metadata["sample_id"].tolist()
    n_samples = len(sample_ids)
    n_snps = len(snp_metadata)

    # Validation
    if dosage.shape != (n_samples, n_snps):
        raise ValueError(
            f"Dosage shape {dosage.shape} does not match "
            f"samples ({n_samples}) x SNPs ({n_snps})"
        )

    for col in ["chr", "pos", "ref", "alt"]:
        if col not in snp_metadata.columns:
            raise ValueError(f"snp_metadata missing required column: {col}")

    # Use snp_id if available, otherwise generate
    if "snp_id" in snp_metadata.columns:
        snp_ids = snp_metadata["snp_id"].tolist()
    else:
        snp_ids = [
            f"{snp_metadata.iloc[i]['chr']}:{snp_metadata.iloc[i]['pos']}"
            for i in range(n_snps)
        ]

    # Write VCF
    lines = [
        "##fileformat=VCFv4.2",
        "##source=CauGEBV_GenotypeSimulator",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
    ]

    # Column header line
    header_cols = [
        "#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO", "FORMAT"
    ] + sample_ids
    lines.append("\t".join(header_cols))

    # Write variant records
    for i in range(n_snps):
        chrom = str(snp_metadata.iloc[i]["chr"])
        pos = int(snp_metadata.iloc[i]["pos"])
        snp_id = snp_ids[i]
        ref = str(snp_metadata.iloc[i]["ref"])
        alt = str(snp_metadata.iloc[i]["alt"])

        # Convert dosages to GT strings
        gt_calls = []
        for j in range(n_samples):
            d = dosage[j, i]
            if np.isnan(d):
                gt_calls.append("./.")
            elif np.isclose(d, 0.0):
                gt_calls.append("0/0")
            elif np.isclose(d, 1.0):
                gt_calls.append("0/1")
            elif np.isclose(d, 2.0):
                gt_calls.append("1/1")
            else:
                gt_calls.append("./.")

        line = (
            f"{chrom}\t{pos}\t{snp_id}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t"
            + "\t".join(gt_calls)
        )
        lines.append(line)

    with open(output_vcf, "w") as f:
        f.write("\n".join(lines))
        f.write("\n")

    return output_vcf
