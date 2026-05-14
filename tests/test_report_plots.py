"""Tests for report plots."""

import numpy as np
import pandas as pd
import pytest
from caugebv.report.plots import (
    plot_model_comparison,
    plot_panel_accuracy_curve,
    plot_candidate_ranking,
    plot_runtime_comparison,
)


@pytest.fixture
def summary_by_model():
    return pd.DataFrame({
        "model_name": ["phenotype", "ridge", "fast-gblup", "caugebv"],
        "eval_type": ["in_sample"] * 4,
        "truth_col": ["TBV"] * 4,
        "n_runs": [11] * 4,
        "mean_Pearson_r": [0.65, 0.68, 0.68, 0.70],
        "mean_Spearman_r": [0.60, 0.62, 0.63, 0.64],
        "mean_MSE": [2.0, 1.8, 1.8, 1.5],
        "mean_runtime_seconds": [0.01, 0.1, 0.2, 1.5],
    })


@pytest.fixture
def panel_summary():
    return pd.DataFrame({
        "panel_method": ["random", "random", "gwas_top", "gwas_top"],
        "panel_size": [50, 300, 50, 300],
        "prediction_model": ["ridge"] * 4,
        "Pearson_r": [0.4, 0.6, 0.5, 0.65],
        "status": ["OK"] * 4,
    })


@pytest.fixture
def candidate_ranking():
    return pd.DataFrame({
        "sample_id": [f"S{i:04d}" for i in range(1, 21)],
        "prediction": np.linspace(10, 5, 20),
        "rank": range(1, 21),
    })


class TestPlots:
    def test_model_comparison(self, summary_by_model, tmp_path):
        path = plot_model_comparison(summary_by_model, tmp_path / "model_comp.pdf")
        assert path.exists()
        assert path.stat().st_size > 0

    def test_panel_accuracy(self, panel_summary, tmp_path):
        path = plot_panel_accuracy_curve(panel_summary, tmp_path / "panel_acc.pdf")
        assert path.exists()
        assert path.stat().st_size > 0

    def test_candidate_ranking(self, candidate_ranking, tmp_path):
        path = plot_candidate_ranking(candidate_ranking, tmp_path / "cand_rank.pdf")
        assert path.exists()
        assert path.stat().st_size > 0

    def test_runtime(self, summary_by_model, tmp_path):
        path = plot_runtime_comparison(summary_by_model, tmp_path / "runtime.pdf")
        assert path.exists()
        assert path.stat().st_size > 0
