"""Tests for weighted GRM calculation."""

import numpy as np
import pytest
from caugebv.grm.weighted_grm import calculate_weighted_grm


class TestWeightedGRM:
    def test_shape(self):
        dosage = np.random.default_rng(42).choice([0, 1, 2], size=(10, 100)).astype(float)
        weights = np.ones(100)
        G = calculate_weighted_grm(dosage, weights)
        assert G.shape == (10, 10)

    def test_weights_length_error(self):
        dosage = np.ones((5, 10))
        weights = np.ones(5)  # wrong length
        with pytest.raises(ValueError, match="length"):
            calculate_weighted_grm(dosage, weights)

    def test_negative_weights_error(self):
        dosage = np.ones((5, 10))
        weights = np.array([-1.0] * 10)
        with pytest.raises(ValueError, match="non-negative"):
            calculate_weighted_grm(dosage, weights)

    def test_uniform_weights_match_standard(self):
        from caugebv.grm.vanraden import calculate_vanraden_grm
        dosage = np.random.default_rng(42).choice([0, 1, 2], size=(8, 50)).astype(float)
        G_std = calculate_vanraden_grm(dosage)
        weights = np.ones(50)
        G_w = calculate_weighted_grm(dosage, weights)
        assert np.allclose(G_std, G_w, atol=1e-8)
