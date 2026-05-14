"""Tests for evaluation metrics."""

import numpy as np
import pandas as pd
import pytest
from caugebv.evaluation.metrics import (
    pearson_corr,
    spearman_corr,
    mse,
    bias_slope,
    top_k_overlap,
    evaluate_predictions,
)


class TestPearsonCorr:
    def test_perfect_corr(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert abs(pearson_corr(y, y) - 1.0) < 1e-10

    def test_nan_with_few_samples(self):
        y = np.array([1.0, 2.0])
        assert np.isnan(pearson_corr(y, y))


class TestSpearmanCorr:
    def test_perfect_monotonic(self):
        y1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y2 = y1 * 2 + 1
        assert abs(spearman_corr(y1, y2) - 1.0) < 1e-10

    def test_nan_with_few_samples(self):
        assert np.isnan(spearman_corr(np.array([1.0, 2.0]), np.array([1.0, 2.0])))


class TestMSE:
    def test_zero_error(self):
        y = np.array([1.0, 2.0, 3.0])
        assert mse(y, y) == 0.0

    def test_positive_error(self):
        y1 = np.array([0.0, 0.0])
        y2 = np.array([3.0, 4.0])
        assert mse(y1, y2) > 0


class TestBiasSlope:
    def test_identity(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert abs(bias_slope(y, y) - 1.0) < 1e-10

    def test_nan_with_few(self):
        assert np.isnan(bias_slope(np.array([1.0, 2.0]), np.array([1.0, 2.0])))


class TestTopKOverlap:
    def test_perfect_overlap(self):
        y = np.array([10.0, 20.0, 30.0, 40.0])
        assert top_k_overlap(y, y, k=2) == 1.0

    def test_no_overlap(self):
        y1 = np.array([1.0, 2.0, 3.0, 4.0])
        y2 = np.array([4.0, 3.0, 2.0, 1.0])
        # Top 2 of y1 are indices 2,3; top 2 of y2 are indices 0,1
        assert top_k_overlap(y1, y2, k=2) == 0.0

    def test_proportion_k(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        r = top_k_overlap(y, y, k=0.2)  # top 20% = top 2
        assert r == 1.0


class TestEvaluatePredictions:
    def test_all_metrics_returned(self):
        truth = pd.DataFrame({"sample_id": ["S1", "S2", "S3", "S4", "S5"],
                              "TBV": [1.0, 2.0, 3.0, 4.0, 5.0]})
        preds = pd.DataFrame({"sample_id": ["S1", "S2", "S3", "S4", "S5"],
                              "prediction": [1.1, 1.9, 3.1, 3.9, 5.0]})
        metrics = evaluate_predictions(truth, preds, truth_col="TBV")
        assert "n_samples" in metrics
        assert "Pearson_r" in metrics
        assert "Spearman_r" in metrics
        assert "MSE" in metrics
        assert "bias_slope" in metrics
        assert "top_5_percent_overlap" in metrics
        assert "top_10_percent_overlap" in metrics

    def test_sample_alignment(self):
        truth = pd.DataFrame({"sample_id": ["S1", "S3", "S2"],
                              "TBV": [1.0, 3.0, 2.0]})
        preds = pd.DataFrame({"sample_id": ["S2", "S1", "S3"],
                              "prediction": [2.0, 1.0, 3.0]})
        metrics = evaluate_predictions(truth, preds, truth_col="TBV")
        assert metrics["Pearson_r"] == pytest.approx(1.0)
