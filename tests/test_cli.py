"""
Test CLI functionality.
"""

import sys
from pathlib import Path
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent.parent))

from caugebv.cli import app

runner = CliRunner()


def test_cli_help():
    """Test that CLI help works."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "CauGEBV" in result.output


def test_version_command():
    """Test version command."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "0.0.1" in result.output


def test_qc_help():
    """Test qc command help."""
    result = runner.invoke(app, ["qc", "--help"])
    assert result.exit_code == 0
    assert "quality control" in result.output.lower()


def test_simulate_help():
    """Test simulate command help."""
    result = runner.invoke(app, ["simulate", "--help"])
    assert result.exit_code == 0
    assert "simulated" in result.output.lower()


def test_fit_help():
    """Test fit command help."""
    result = runner.invoke(app, ["fit", "--help"])
    assert result.exit_code == 0
    assert "fit" in result.output.lower()


def test_predict_help():
    """Test predict command help."""
    result = runner.invoke(app, ["predict", "--help"])
    assert result.exit_code == 0
    assert "predict" in result.output.lower()


def test_benchmark_help():
    """Test benchmark command help."""
    result = runner.invoke(app, ["benchmark", "--help"])
    assert result.exit_code == 0
    assert "benchmark" in result.output.lower()


def test_panel_help():
    """Test panel command help."""
    result = runner.invoke(app, ["panel", "--help"])
    assert result.exit_code == 0
    assert "panel" in result.output.lower()


def test_report_help():
    """Test report command help."""
    result = runner.invoke(app, ["report", "--help"])
    assert result.exit_code == 0
    assert "report" in result.output.lower()
