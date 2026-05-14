"""Tests for VanRaden GRM calculation."""

import numpy as np
import pytest
from caugebv.grm.vanraden import (
    calculate_allele_frequencies,
    calculate_vanraden_grm,
    validate_grm,
)


class TestCalculateAlleleFrequencies:
    def test_basic(self):
        dosage = np.array([[0.0, 2.0], [1.0, 2.0], [0.0, 0.0]])
        p = calculate_allele_frequencies(dosage)
        assert p.shape == (2,)
        assert abs(p[0] - 1.0 / 6.0) < 1e-10  # mean=1/3, p=1/6
        assert abs(p[1] - 2.0 / 3.0) < 1e-10  # mean=4/3, p=2/3


class TestCalculateVanRadenGRM:
    def test_shape(self):
        dosage = np.random.default_rng(42).choice([0, 1, 2], size=(10, 100)).astype(float)
        G = calculate_vanraden_grm(dosage)
        assert G.shape == (10, 10)

    def test_symmetric(self):
        dosage = np.random.default_rng(42).choice([0, 1, 2], size=(10, 100)).astype(float)
        G = calculate_vanraden_grm(dosage)
        assert np.allclose(G, G.T, atol=1e-8)

    def test_monomorphic_no_crash(self):
        dosage = np.zeros((5, 3), dtype=float)
        G = calculate_vanraden_grm(dosage)
        assert G.shape == (5, 5)


class TestValidateGRM:
    def test_all_checks(self):
        G = np.eye(5)
        diag = validate_grm(G)
        assert diag["is_square"]
        assert diag["is_symmetric"]
        assert diag["n_samples"] == 5
