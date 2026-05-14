"""Verify key delivery output files exist."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


class TestDeliveryOutputs:
    def test_readme_exists(self):
        assert (PROJECT_ROOT / "README.md").exists()

    def test_readme_has_quick_start(self):
        content = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        assert "Quick Start" in content or "## Installation" in content

    def test_pyproject_valid(self):
        import tomllib
        with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
            cfg = tomllib.load(f)
        assert "project" in cfg

    def test_cli_entry_point(self):
        import tomllib
        with open(PROJECT_ROOT / "pyproject.toml", "rb") as f:
            cfg = tomllib.load(f)
        scripts = cfg.get("project", {}).get("scripts", {})
        assert "caugebv" in scripts

    def test_task_tree_has_done(self):
        content = (PROJECT_ROOT / "TASK_TREE.md").read_text(encoding="utf-8")
        assert "- **Status**: DONE" in content

    def test_project_state_json(self):
        with open(PROJECT_ROOT / "PROJECT_STATE.json", encoding="utf-8") as f:
            state = json.load(f)
        assert state.get("current_phase") in ("R1", "V1", "D1")

    def test_results_index_has_entries(self):
        idx = PROJECT_ROOT / "RESULTS_INDEX.csv"
        assert idx.exists()
        lines = idx.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) > 1  # header + at least one entry

    def test_docs_folder_has_10_files(self):
        docs = sorted((PROJECT_ROOT / "docs").glob("*.md"))
        assert len(docs) >= 10
