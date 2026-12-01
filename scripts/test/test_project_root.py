"""Project assets can be selected independently of installed module paths."""
import os
from pathlib import Path
import subprocess
import sys

from core import project_root


def test_project_root_defaults_to_module_parent(monkeypatch, tmp_path):
    monkeypatch.delenv("QBOT_PROJECT_ROOT", raising=False)
    assert project_root(str(tmp_path / "core" / "dataset.py")) == tmp_path


def test_training_and_replay_filter_use_explicit_project_root(tmp_path):
    env = os.environ.copy()
    env["QBOT_PROJECT_ROOT"] = str(tmp_path)
    code = (
        "from pathlib import Path; from core import training, dataset; "
        "import expert_collection, autonomous_collection; from tools import export_onnx; "
        f"root=Path({str(tmp_path)!r}).resolve(); "
        "assert training.ROOT == root; "
        "assert dataset.FILTER_REPLAY_ROOT == root; "
        "assert expert_collection.ROOT == root; "
        "assert autonomous_collection.ROOT == root; "
        "assert export_onnx.DEFAULT_TRAINING_CONFIG == root / 'params/qbot2e_sim09_training.yaml'; "
        "assert dataset.FILTER_REPLAY_VALIDATION == root / "
        "'dataset/scenario_design/four_obstacle_validation_test/validation_pool/scenario_manifest.jsonl'"
    )
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
