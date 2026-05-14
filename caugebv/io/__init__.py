"""
Input/Output module for CauGEBV.

Handles VCF reading, phenotype loading, covariate loading, and data export.
"""

from .vcf_reader import VCFReader, GenotypeData

__all__ = ["VCFReader", "GenotypeData"]
