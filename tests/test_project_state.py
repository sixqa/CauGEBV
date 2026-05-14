"""
Test project state files.
"""

import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def test_project_state_json_exists():
    """Test that PROJECT_STATE.json exists."""
    state_path = PROJECT_ROOT / "PROJECT_STATE.json"
    assert state_path.exists()


def test_project_state_json_valid():
    """Test that PROJECT_STATE.json is valid JSON."""
    state_path = PROJECT_ROOT / "PROJECT_STATE.json"
    with open(state_path, encoding="utf-8") as f:
        state = json.load(f)
    assert "project_name" in state
    assert state["project_name"] == "CauGEBV"


def test_task_tree_exists():
    """Test that TASK_TREE.md exists."""
    task_tree_path = PROJECT_ROOT / "TASK_TREE.md"
    assert task_tree_path.exists()


def test_run_log_exists():
    """Test that RUN_LOG.md exists."""
    run_log_path = PROJECT_ROOT / "RUN_LOG.md"
    assert run_log_path.exists()


def test_decisions_exists():
    """Test that DECISIONS.md exists."""
    decisions_path = PROJECT_ROOT / "DECISIONS.md"
    assert decisions_path.exists()


def test_experiment_registry_exists():
    """Test that EXPERIMENT_REGISTRY.csv exists."""
    registry_path = PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv"
    assert registry_path.exists()


def test_experiment_registry_has_headers():
    """Test that EXPERIMENT_REGISTRY.csv has proper headers."""
    registry_path = PROJECT_ROOT / "EXPERIMENT_REGISTRY.csv"
    with open(registry_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
    assert "experiment_id" in headers
    assert "scenario_id" in headers


def test_results_index_exists():
    """Test that RESULTS_INDEX.csv exists."""
    results_path = PROJECT_ROOT / "RESULTS_INDEX.csv"
    assert results_path.exists()


def test_results_index_has_headers():
    """Test that RESULTS_INDEX.csv has proper headers."""
    results_path = PROJECT_ROOT / "RESULTS_INDEX.csv"
    with open(results_path, newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
    assert "timestamp" in headers
    assert "phase" in headers
