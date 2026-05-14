"""
Genomic Relationship Matrix (GRM) module for CauGEBV.
"""

from .vanraden import (
    calculate_allele_frequencies,
    calculate_vanraden_grm,
    validate_grm,
)
from .weighted_grm import calculate_weighted_grm

__all__ = [
    "calculate_allele_frequencies",
    "calculate_vanraden_grm",
    "validate_grm",
    "calculate_weighted_grm",
]
