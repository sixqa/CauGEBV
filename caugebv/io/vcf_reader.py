"""
VCF Reader module for CauGEBV.

Provides unified interface for reading SNP VCF files and extracting
genotype dosage data.

Backend support:
- cyvcf2 (preferred, faster)
- pysam (fallback)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
import json
import warnings
import numpy as np
import pandas as pd


# Try to import VCF backends
try:
    import cyvcf2
    CYVCF2_AVAILABLE = True
except ImportError:
    CYVCF2_AVAILABLE = False

try:
    import pysam
    PYSAM_AVAILABLE = True
except ImportError:
    PYSAM_AVAILABLE = False

# Pure-Python VCF parser always available as fallback
PURE_PYTHON_AVAILABLE = True


@dataclass
class GenotypeData:
    """
    Unified genotype data container.
    
    Attributes:
        samples: List of sample IDs
        snps: List of SNP IDs (chr:pos format)
        dosage: 2D numpy array (samples x snps) with genotype dosages (0, 1, 2, NaN)
        snp_metadata: DataFrame with SNP information
        sample_metadata: DataFrame with sample information
        source_vcf: Path to source VCF file
    """
    samples: List[str]
    snps: List[str]
    dosage: np.ndarray
    snp_metadata: pd.DataFrame
    sample_metadata: pd.DataFrame
    source_vcf: str
    
    def __post_init__(self):
        """Validate dimensions after initialization."""
        n_samples = len(self.samples)
        n_snps = len(self.snps)
        if self.dosage.shape != (n_samples, n_snps):
            raise ValueError(
                f"Dosage array shape {self.dosage.shape} does not match "
                f"samples ({n_samples}) x SNPs ({n_snps})"
            )


def is_biallelic_snp(ref: str, alts: List[str]) -> bool:
    """
    Check if variant is a biallelic SNP.
    
    Args:
        ref: Reference allele
        alts: List of alternate alleles
        
    Returns:
        True if biallelic SNP (single base substitution)
    """
    # Must have exactly one alternate allele
    if len(alts) != 1:
        return False
    
    alt = alts[0]
    
    # Both ref and alt must be single characters (A, C, G, T, N)
    if len(ref) != 1 or len(alt) != 1:
        return False
    
    # Must be valid DNA bases
    valid_bases = {'A', 'C', 'G', 'T', 'N', 'a', 'c', 'g', 't', 'n'}
    if ref.upper() not in valid_bases or alt.upper() not in valid_bases:
        return False
    
    return True


def genotype_to_dosage(gt: str) -> float:
    """
    Convert genotype string to dosage value.
    
    Args:
        gt: Genotype string (e.g., "0/0", "0|1", "./.")
        
    Returns:
        Dosage value (0.0, 1.0, 2.0) or np.nan for missing
    """
    if gt is None or gt == '.' or './' in gt or '/.' in gt or '.|' in gt or '|.' in gt:
        return np.nan
    
    # Remove phasing indicator
    gt = gt.replace('|', '/')
    
    # Split alleles
    alleles = gt.split('/')
    
    if len(alleles) != 2:
        return np.nan
    
    try:
        a1, a2 = int(alleles[0]), int(alleles[1])
        # Check for missing or invalid alleles
        if a1 < 0 or a2 < 0:
            return np.nan
        return float(a1 + a2)
    except (ValueError, IndexError):
        return np.nan


def calculate_snp_missing_rate(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate missing rate for each SNP.
    
    Args:
        dosage: Dosage matrix (samples x snps)
        
    Returns:
        Array of missing rates per SNP
    """
    n_samples = dosage.shape[0]
    if n_samples == 0:
        return np.array([])
    missing_count = np.isnan(dosage).sum(axis=0)
    return missing_count / n_samples


def calculate_sample_missing_rate(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate missing rate for each sample.
    
    Args:
        dosage: Dosage matrix (samples x snps)
        
    Returns:
        Array of missing rates per sample
    """
    n_snps = dosage.shape[1]
    if n_snps == 0:
        return np.array([])
    missing_count = np.isnan(dosage).sum(axis=1)
    return missing_count / n_snps


def calculate_maf(dosage: np.ndarray) -> np.ndarray:
    """
    Calculate minor allele frequency for each SNP.
    
    Args:
        dosage: Dosage matrix (samples x snps)
        
    Returns:
        Array of MAF values per SNP
    """
    maf = np.zeros(dosage.shape[1])
    for i in range(dosage.shape[1]):
        snp_dosage = dosage[:, i]
        # Remove missing values
        valid = snp_dosage[~np.isnan(snp_dosage)]
        if len(valid) == 0:
            maf[i] = 0.0
        else:
            # Calculate allele frequency
            mean_dosage = np.mean(valid)
            p = mean_dosage / 2  # Alternative allele frequency
            # MAF is the minor allele frequency
            maf[i] = min(p, 1 - p)
    return maf


def build_snp_metadata(
    snp_ids: List[str],
    chroms: List[str],
    positions: List[int],
    refs: List[str],
    alts: List[str],
    dosage: np.ndarray,
) -> pd.DataFrame:
    """
    Build SNP metadata DataFrame.
    
    Args:
        snp_ids: List of SNP IDs
        chroms: List of chromosomes
        positions: List of positions
        refs: List of reference alleles
        alts: List of alternate alleles
        dosage: Dosage matrix
        
    Returns:
        DataFrame with SNP metadata
    """
    n_snps = len(snp_ids)
    
    # Calculate QC metrics
    maf = calculate_maf(dosage)
    missing_rate = calculate_snp_missing_rate(dosage)
    
    # Determine variant types
    is_snp = []
    is_biallelic = []
    is_biallelic_snp = []
    
    for i in range(n_snps):
        ref = refs[i]
        alt_list = [alts[i]] if isinstance(alts[i], str) else alts[i]
        
        # Is SNP (single base)
        snp = len(ref) == 1 and all(len(a) == 1 for a in alt_list)
        is_snp.append(snp)
        
        # Is biallelic
        biallelic = len(alt_list) == 1
        is_biallelic.append(biallelic)
        
        # Is biallelic SNP
        is_biallelic_snp.append(is_biallelic_snp_func(ref, alt_list))
    
    df = pd.DataFrame({
        'snp_id': snp_ids,
        'chr': chroms,
        'pos': positions,
        'ref': refs,
        'alt': alts,
        'maf': maf,
        'missing_rate': missing_rate,
        'is_snp': is_snp,
        'is_biallelic': is_biallelic,
        'is_biallelic_snp': is_biallelic_snp,
    })
    
    return df


def is_biallelic_snp_func(ref: str, alts: List[str]) -> bool:
    """Helper function for biallelic SNP check."""
    if len(alts) != 1:
        return False
    alt = alts[0]
    if len(ref) != 1 or len(alt) != 1:
        return False
    valid_bases = {'A', 'C', 'G', 'T', 'N', 'a', 'c', 'g', 't', 'n'}
    return ref.upper() in valid_bases and alt.upper() in valid_bases


def build_sample_metadata(
    sample_ids: List[str],
    dosage: np.ndarray,
) -> pd.DataFrame:
    """
    Build sample metadata DataFrame.
    
    Args:
        sample_ids: List of sample IDs
        dosage: Dosage matrix
        
    Returns:
        DataFrame with sample metadata
    """
    missing_rate = calculate_sample_missing_rate(dosage)
    
    df = pd.DataFrame({
        'sample_id': sample_ids,
        'missing_rate': missing_rate,
    })
    
    return df


def _get_backend(backend: str = "auto") -> str:
    """
    Determine which VCF backend to use.

    Args:
        backend: Backend choice ("auto", "cyvcf2", "pysam", "pure_python")

    Returns:
        Backend name to use
    """
    if backend == "auto":
        if CYVCF2_AVAILABLE:
            return "cyvcf2"
        elif PYSAM_AVAILABLE:
            return "pysam"
        else:
            return "pure_python"
    elif backend == "cyvcf2":
        if not CYVCF2_AVAILABLE:
            raise ImportError("cyvcf2 not installed. Install with: pip install cyvcf2")
        return "cyvcf2"
    elif backend == "pysam":
        if not PYSAM_AVAILABLE:
            raise ImportError("pysam not installed. Install with: pip install pysam")
        return "pysam"
    elif backend == "pure_python":
        return "pure_python"
    else:
        raise ValueError(f"Unknown backend: {backend}")


def list_vcf_samples(vcf_path: Union[str, Path], backend: str = "auto") -> List[str]:
    """
    List sample IDs from VCF file.

    Args:
        vcf_path: Path to VCF file
        backend: VCF backend to use

    Returns:
        List of sample IDs
    """
    vcf_path = Path(vcf_path)
    if not vcf_path.exists():
        raise FileNotFoundError(f"VCF file not found: {vcf_path}")

    backend = _get_backend(backend)

    if backend == "cyvcf2":
        vcf = cyvcf2.VCF(str(vcf_path))
        samples = vcf.samples
        vcf.close()
        return samples
    elif backend == "pysam":
        with pysam.VariantFile(str(vcf_path)) as vcf:
            return list(vcf.header.samples)
    else:
        return _list_vcf_samples_pure_python(vcf_path)


def read_vcf(
    vcf_path: Union[str, Path],
    *,
    max_variants: Optional[int] = None,
    region: Optional[str] = None,
    min_maf: Optional[float] = None,
    max_snp_missing: Optional[float] = None,
    max_sample_missing: Optional[float] = None,
    cache_path: Optional[Union[str, Path]] = None,
    backend: str = "auto",
    snp_only: bool = True,
    biallelic_only: bool = True,
) -> GenotypeData:
    """
    Read VCF file and return GenotypeData object.
    
    Args:
        vcf_path: Path to VCF file (.vcf or .vcf.gz)
        max_variants: Maximum number of variants to read (None = all)
        region: Genomic region to read (e.g., "chr1:1000-2000")
        min_maf: Minimum minor allele frequency filter
        max_snp_missing: Maximum missing rate per SNP
        max_sample_missing: Maximum missing rate per sample
        cache_path: Path to save/load cached data
        backend: VCF backend ("auto", "cyvcf2", "pysam")
        snp_only: If True, only keep SNP variants
        biallelic_only: If True, only keep biallelic SNPs
        
    Returns:
        GenotypeData object
        
    Raises:
        FileNotFoundError: If VCF file not found
        ImportError: If no VCF backend available
    """
    vcf_path = Path(vcf_path)
    
    if not vcf_path.exists():
        raise FileNotFoundError(f"VCF file not found: {vcf_path}")
    
    # Check for cached data
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            try:
                return load_genotype_cache(cache_path)
            except Exception as e:
                warnings.warn(f"Failed to load cache: {e}. Re-reading VCF.")
    
    # Determine backend
    backend = _get_backend(backend)
    
    # Read VCF using selected backend
    if backend == "cyvcf2":
        data = _read_vcf_cyvcf2(
            vcf_path,
            max_variants=max_variants,
            region=region,
            snp_only=snp_only,
            biallelic_only=biallelic_only,
        )
    elif backend == "pysam":
        data = _read_vcf_pysam(
            vcf_path,
            max_variants=max_variants,
            region=region,
            snp_only=snp_only,
            biallelic_only=biallelic_only,
        )
    else:  # pure_python
        data = _read_vcf_pure_python(
            vcf_path,
            max_variants=max_variants,
            region=region,
            snp_only=snp_only,
            biallelic_only=biallelic_only,
        )
    
    # Apply QC filters
    if min_maf is not None or max_snp_missing is not None or max_sample_missing is not None:
        data = _apply_qc_filters(data, min_maf, max_snp_missing, max_sample_missing)
    
    # Save cache if requested
    if cache_path is not None:
        save_genotype_cache(data, cache_path)
    
    return data


def _read_vcf_cyvcf2(
    vcf_path: Path,
    max_variants: Optional[int],
    region: Optional[str],
    snp_only: bool,
    biallelic_only: bool,
) -> GenotypeData:
    """Read VCF using cyvcf2 backend."""
    vcf = cyvcf2.VCF(str(vcf_path))
    
    samples = vcf.samples
    n_samples = len(samples)
    
    # Collect variant data
    snp_ids = []
    chroms = []
    positions = []
    refs = []
    alts = []
    dosages_list = []
    
    variant_iter = vcf(region) if region else vcf
    
    for i, variant in enumerate(variant_iter):
        if max_variants is not None and i >= max_variants:
            break
        
        ref = variant.REF
        alt_list = variant.ALT
        
        # Filter: SNP only
        if snp_only:
            if len(ref) != 1:
                continue
            if not all(len(a) == 1 for a in alt_list if a):
                continue
        
        # Filter: Biallelic only
        if biallelic_only:
            if len(alt_list) != 1:
                continue
            if not is_biallelic_snp(ref, alt_list):
                continue
        
        # Extract genotypes
        genotypes = variant.genotypes  # List of [allele1, allele2, phased]
        dosage_row = []
        
        for gt in genotypes:
            if gt is None or gt[0] < 0 or gt[1] < 0:
                dosage_row.append(np.nan)
            else:
                dosage_row.append(float(gt[0] + gt[1]))
        
        snp_ids.append(f"{variant.CHROM}:{variant.POS}")
        chroms.append(variant.CHROM)
        positions.append(variant.POS)
        refs.append(ref)
        alts.append(alt_list[0] if alt_list else "")
        dosages_list.append(dosage_row)
    
    vcf.close()
    
    # Convert to numpy array
    if len(dosages_list) == 0:
        dosage = np.zeros((n_samples, 0))
    else:
        dosage = np.array(dosages_list).T  # Transpose to samples x snps
    
    # Build metadata
    snp_metadata = build_snp_metadata(snp_ids, chroms, positions, refs, alts, dosage)
    sample_metadata = build_sample_metadata(samples, dosage)
    
    return GenotypeData(
        samples=samples,
        snps=snp_ids,
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf=str(vcf_path),
    )


def _read_vcf_pysam(
    vcf_path: Path,
    max_variants: Optional[int],
    region: Optional[str],
    snp_only: bool,
    biallelic_only: bool,
) -> GenotypeData:
    """Read VCF using pysam backend."""
    with pysam.VariantFile(str(vcf_path)) as vcf:
        samples = list(vcf.header.samples)
        n_samples = len(samples)
        
        # Collect variant data
        snp_ids = []
        chroms = []
        positions = []
        refs = []
        alts = []
        dosages_list = []
        
        variant_iter = vcf.fetch(region) if region else vcf
        
        for i, record in enumerate(variant_iter):
            if max_variants is not None and i >= max_variants:
                break
            
            ref = record.ref
            alt_list = list(record.alts) if record.alts else []
            
            # Filter: SNP only
            if snp_only:
                if len(ref) != 1:
                    continue
                if not all(len(a) == 1 for a in alt_list):
                    continue
            
            # Filter: Biallelic only
            if biallelic_only:
                if len(alt_list) != 1:
                    continue
                if not is_biallelic_snp(ref, alt_list):
                    continue
            
            # Extract genotypes
            dosage_row = []
            for sample in samples:
                call = record.samples.get(sample)
                if call is None:
                    dosage_row.append(np.nan)
                else:
                    gt = call.get('GT')
                    if gt is None:
                        dosage_row.append(np.nan)
                    else:
                        # gt is a tuple like (0, 1) or (None, 1)
                        if gt[0] is None or gt[1] is None:
                            dosage_row.append(np.nan)
                        else:
                            dosage_row.append(float(gt[0] + gt[1]))
            
            snp_ids.append(f"{record.chrom}:{record.pos}")
            chroms.append(record.chrom)
            positions.append(record.pos)
            refs.append(ref)
            alts.append(alt_list[0] if alt_list else "")
            dosages_list.append(dosage_row)
    
    # Convert to numpy array
    if len(dosages_list) == 0:
        dosage = np.zeros((n_samples, 0))
    else:
        dosage = np.array(dosages_list).T  # Transpose to samples x snps
    
    # Build metadata
    snp_metadata = build_snp_metadata(snp_ids, chroms, positions, refs, alts, dosage)
    sample_metadata = build_sample_metadata(samples, dosage)
    
    return GenotypeData(
        samples=samples,
        snps=snp_ids,
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf=str(vcf_path),
    )


def _list_vcf_samples_pure_python(vcf_path: Path) -> List[str]:
    """List sample IDs from VCF header using pure Python parser."""
    with open(vcf_path) as f:
        for line in f:
            if line.startswith("#CHROM"):
                parts = line.strip().split("\t")
                return parts[9:]  # Samples start at column 9
    return []


def _read_vcf_pure_python(
    vcf_path: Path,
    max_variants: Optional[int],
    region: Optional[str],
    snp_only: bool,
    biallelic_only: bool,
) -> GenotypeData:
    """Read VCF using pure Python parser (fallback, no C dependencies)."""
    # Parse region filter
    region_chrom = None
    region_start = None
    region_end = None
    if region:
        parts = region.replace(":", "-").replace("..", "-").split("-")
        region_chrom = parts[0]
        if len(parts) > 1:
            region_start = int(parts[1])
        if len(parts) > 2:
            region_end = int(parts[2])

    samples = []
    snp_ids = []
    chroms = []
    positions = []
    refs = []
    alts = []
    dosages_list = []

    with open(vcf_path) as f:
        for line in f:
            if line.startswith("##"):
                continue
            if line.startswith("#CHROM"):
                parts = line.strip().split("\t")
                samples = parts[9:]
                continue
            if not samples:
                continue

            parts = line.strip().split("\t")
            if len(parts) < 10:
                continue

            chrom = parts[0]
            pos = int(parts[1])
            snp_id = parts[2]
            ref = parts[3]
            alt_str = parts[4]
            fmt = parts[8]
            gt_data = parts[9:]

            # Apply region filter
            if region_chrom is not None:
                if chrom != region_chrom:
                    continue
                if region_start is not None and pos < region_start:
                    continue
                if region_end is not None and pos > region_end:
                    continue

            alt_list = alt_str.split(",")

            # Filter: SNP only
            if snp_only:
                if len(ref) != 1 or not all(len(a) == 1 for a in alt_list):
                    continue

            # Filter: Biallelic only
            if biallelic_only:
                if len(alt_list) != 1 or not is_biallelic_snp(ref, alt_list):
                    continue

            # Apply max_variants limit
            if max_variants is not None and len(snp_ids) >= max_variants:
                continue

            # Extract GT field index
            fmt_fields = fmt.split(":")
            gt_idx = fmt_fields.index("GT") if "GT" in fmt_fields else 0

            dosage_row = []
            for gt_str in gt_data:
                gt_field = gt_str.split(":")[gt_idx]
                dosage_row.append(genotype_to_dosage(gt_field))

            snp_ids.append(f"{chrom}:{pos}" if snp_id == "." else snp_id)
            chroms.append(chrom)
            positions.append(pos)
            refs.append(ref)
            alts.append(alt_list[0])
            dosages_list.append(dosage_row)

    # Convert to numpy array
    n_samples = len(samples)
    if len(dosages_list) == 0:
        dosage = np.zeros((n_samples, 0))
    else:
        dosage = np.array(dosages_list).T

    # Build metadata
    snp_metadata = build_snp_metadata(snp_ids, chroms, positions, refs, alts, dosage)
    sample_metadata = build_sample_metadata(samples, dosage)

    return GenotypeData(
        samples=samples,
        snps=snp_ids,
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf=str(vcf_path),
    )


def _apply_qc_filters(
    data: GenotypeData,
    min_maf: Optional[float],
    max_snp_missing: Optional[float],
    max_sample_missing: Optional[float],
) -> GenotypeData:
    """Apply QC filters to GenotypeData."""
    mask_snps = np.ones(len(data.snps), dtype=bool)
    mask_samples = np.ones(len(data.samples), dtype=bool)
    
    # Filter SNPs by MAF
    if min_maf is not None:
        mask_snps &= data.snp_metadata['maf'].values >= min_maf
    
    # Filter SNPs by missing rate
    if max_snp_missing is not None:
        mask_snps &= data.snp_metadata['missing_rate'].values <= max_snp_missing
    
    # Filter samples by missing rate
    if max_sample_missing is not None:
        mask_samples &= data.sample_metadata['missing_rate'].values <= max_sample_missing
    
    # Apply filters
    filtered_snps = [s for s, m in zip(data.snps, mask_snps) if m]
    filtered_samples = [s for s, m in zip(data.samples, mask_samples) if m]
    filtered_dosage = data.dosage[np.ix_(mask_samples, mask_snps)]
    filtered_snp_metadata = data.snp_metadata[mask_snps].reset_index(drop=True)
    filtered_sample_metadata = data.sample_metadata[mask_samples].reset_index(drop=True)
    
    return GenotypeData(
        samples=filtered_samples,
        snps=filtered_snps,
        dosage=filtered_dosage,
        snp_metadata=filtered_snp_metadata,
        sample_metadata=filtered_sample_metadata,
        source_vcf=data.source_vcf,
    )


def save_genotype_cache(data: GenotypeData, cache_path: Union[str, Path]) -> None:
    """
    Save GenotypeData to cache.
    
    Args:
        data: GenotypeData object
        cache_path: Path to cache directory
    """
    cache_path = Path(cache_path)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    # Save dosage matrix
    np.savez_compressed(
        cache_path / "dosage.npz",
        dosage=data.dosage,
        samples=np.array(data.samples),
        snps=np.array(data.snps),
    )
    
    # Save metadata
    data.snp_metadata.to_csv(cache_path / "snp_metadata.csv", index=False)
    data.sample_metadata.to_csv(cache_path / "sample_metadata.csv", index=False)
    
    # Save manifest
    manifest = {
        "source_vcf": data.source_vcf,
        "n_samples": len(data.samples),
        "n_snps": len(data.snps),
        "version": "1.0",
    }
    with open(cache_path / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def load_genotype_cache(cache_path: Union[str, Path]) -> GenotypeData:
    """
    Load GenotypeData from cache.
    
    Args:
        cache_path: Path to cache directory
        
    Returns:
        GenotypeData object
    """
    cache_path = Path(cache_path)
    
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    
    # Load dosage matrix
    npz_data = np.load(cache_path / "dosage.npz")
    dosage = npz_data["dosage"]
    samples = npz_data["samples"].tolist()
    snps = npz_data["snps"].tolist()
    
    # Load metadata
    snp_metadata = pd.read_csv(cache_path / "snp_metadata.csv")
    sample_metadata = pd.read_csv(cache_path / "sample_metadata.csv")
    
    # Load manifest
    with open(cache_path / "manifest.json") as f:
        manifest = json.load(f)
    
    return GenotypeData(
        samples=samples,
        snps=snps,
        dosage=dosage,
        snp_metadata=snp_metadata,
        sample_metadata=sample_metadata,
        source_vcf=manifest["source_vcf"],
    )


class VCFReader:
    """
    Reader for SNP VCF files (legacy interface, use read_vcf function instead).
    
    Supports:
    - .vcf files
    - .vcf.gz files (compressed)
    - .vcf.gz with .tbi index
    
    Default behavior:
    - Only processes SNP variants
    - Only retains biallelic SNPs
    - Extracts genotype dosages (0, 1, 2)
    - Handles missing genotypes as NaN
    """
    
    def __init__(
        self,
        vcf_path: Union[str, Path],
        snp_only: bool = True,
        biallelic_only: bool = True,
        min_maf: Optional[float] = None,
        max_missing_rate: Optional[float] = None,
        backend: str = "auto",
    ):
        """
        Initialize VCF reader.
        
        Args:
            vcf_path: Path to VCF file (.vcf or .vcf.gz)
            snp_only: If True, only keep SNP variants (default: True)
            biallelic_only: If True, only keep biallelic SNPs (default: True)
            min_maf: Minimum minor allele frequency filter (optional)
            max_missing_rate: Maximum missing rate per SNP (optional)
            backend: VCF backend ("auto", "cyvcf2", "pysam")
        """
        self.vcf_path = Path(vcf_path)
        self.snp_only = snp_only
        self.biallelic_only = biallelic_only
        self.min_maf = min_maf
        self.max_missing_rate = max_missing_rate
        self.backend = backend
        
        if not self.vcf_path.exists():
            raise FileNotFoundError(f"VCF file not found: {self.vcf_path}")
    
    def read(self) -> GenotypeData:
        """
        Read VCF file and return GenotypeData object.
        
        Returns:
            GenotypeData object containing samples, SNPs, dosages, and metadata
        """
        return read_vcf(
            self.vcf_path,
            min_maf=self.min_maf,
            max_snp_missing=self.max_missing_rate,
            snp_only=self.snp_only,
            biallelic_only=self.biallelic_only,
            backend=self.backend,
        )
    
    def get_sample_list(self) -> List[str]:
        """
        Get list of sample IDs from VCF header.
        
        Returns:
            List of sample IDs
        """
        return list_vcf_samples(self.vcf_path, backend=self.backend)
    
    def get_snp_count(self) -> int:
        """
        Get total number of SNPs in VCF.
        
        Returns:
            Number of SNP variants
        """
        data = self.read()
        return len(data.snps)
    
    def validate(self) -> bool:
        """
        Validate VCF file format and contents.
        
        Returns:
            True if valid, False otherwise
        """
        try:
            self.read()
            return True
        except Exception:
            return False
