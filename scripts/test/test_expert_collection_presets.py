"""Exercise expert presets without launching collection or touching real banks."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "run_expert_collection.sh"


@pytest.fixture
def sandbox(tmp_path):
    root = tmp_path / "ws/src/qbot2e_sim"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy2(SOURCE, scripts / SOURCE.name)
    (scripts / "expert_collection.py").write_text('import json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    workspace = root.parents[1]
    (workspace / "install").mkdir(parents=True)
    (workspace / "install/setup.bash").write_text('ros2() { printf "%s\\n" "$QBOT_FIXTURE_SHARE"; }\n')
    share = tmp_path / "share"
    (share / "launch").mkdir(parents=True)
    (share / "launch/lab_qbot2e_expert_session.launch.py").touch()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "pgrep").write_text('#!/bin/sh\nexit "${QBOT_FAKE_BUSY:-1}"\n')
    (fake_bin / "pgrep").chmod(0o755)
    env = os.environ.copy()
    env.update(PATH=str(fake_bin) + os.pathsep + env["PATH"], QBOT_FIXTURE_SHARE=str(share), QBOT_FAKE_BUSY="1")
    pool = root / "dataset/scenario_design/extensions/v14_moving_box_expert_pool"
    pool.mkdir(parents=True)
    (pool / "scenario_manifest.jsonl").touch()
    (pool / "materialization_index.json").touch()
    progress = root / "dataset/collection_runs/expert_extension_v2/operator_progress.json"
    progress.parent.mkdir(parents=True)
    progress.write_text('{"target": 4321}\n')
    gbl = root / "dataset/scenario_design/goal_behind_obstacle_v1/farther_start_040_handoff_20261029/scenario_manifest.jsonl"
    gbl.parent.mkdir(parents=True)
    gbl.touch()
    index = root / "dataset/scenario_design/generated_gbl_farther_start_040_20261029/materialization_index.json"
    index.parent.mkdir(parents=True)
    index.touch()
    return root, scripts / SOURCE.name, env


def run_preset(sandbox, name, *args):
    _, command, env = sandbox
    return subprocess.run([str(command), "--preset", name, *args], env=env,
                          capture_output=True, text=True, timeout=15)


@pytest.mark.parametrize("name,target", [("dynamic", "4321"), ("reconciliation", "5998"),
                                           ("five-layouts", "5998"), ("gbl", "887")])
def test_preset_forwards_its_contract_and_user_arguments(sandbox, name, target):
    root, _, _ = sandbox
    result = run_preset(sandbox, name, "--target", "123", "--note", "value with space")
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--target") + 1] == target
    assert args[-4:] == ["--target", "123", "--note", "value with space"]
    if name == "dynamic":
        assert args[args.index("--progress") + 1] == str(root / "dataset/collection_runs/expert_extension_v2/operator_progress.json")
    if name == "five-layouts":
        assert "v12_five_layouts_25_scrambles/handoff_ready" in args[args.index("--scenario-manifest") + 1]
    if name == "gbl":
        assert "--repeat-approved-scenarios" in args and "GBL_" in args
        progress = root / "dataset/collection_runs/goal_behind_obstacle_expert_v1/operator_progress.json"
        assert json.loads(progress.read_text())["target"] == 1000


def test_dynamic_missing_progress_fails_closed(sandbox):
    root, _, _ = sandbox
    progress = root / "dataset/collection_runs/expert_extension_v2/operator_progress.json"
    progress.unlink()
    result = run_preset(sandbox, "dynamic")
    assert result.returncode == 2 and "refusing to create or reset" in result.stderr
    assert not progress.exists()


def test_gbl_busy_fails_before_creating_progress(sandbox):
    root, _, env = sandbox
    env["QBOT_FAKE_BUSY"] = "0"
    result = run_preset(sandbox, "gbl")
    assert result.returncode == 3 and "Another Gazebo" in result.stderr
    assert not (root / "dataset/collection_runs/goal_behind_obstacle_expert_v1/operator_progress.json").exists()
