import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expert_collection import ExpertCollectionHostError, SubprocessExpertSceneBackend
from test_collection_session_manager import manager


def backend(tmp_path):
    manifest = tmp_path / "catalog.jsonl"
    manifest.write_text("\n", encoding="utf-8")
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"entries": []}), encoding="utf-8")
    return SubprocessExpertSceneBackend(
        manifest_path=manifest, materialization_index_path=index,
        artifact_root=tmp_path / "artifacts", review_root=tmp_path / "reviews",
        startup_timeout_s=1.0, completion_timeout_s=1.0, gui=False,
    )


def test_host_reads_only_identity_bound_review(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=2)
    host = backend(tmp_path)
    paths = host._paths_for(active.request.request_id)
    paths["root"].mkdir(parents=True)
    paths["completion"].write_text(json.dumps({"terminal_reason": "GOAL"}), encoding="utf-8")
    ready = active.coordinator.episode_handler.ready
    paths["review"].parent.mkdir(parents=True)
    paths["review"].write_text(json.dumps({
        "request_id": active.request.request_id, "run_id": active.run_id,
        "episode_id": ready.reset_generation, "scenario_instance_id": ready.scenario_instance_id,
        "review_id": "r1", "reviewer_id": "operator", "outcome": "GOAL",
        "expert_quality_approved": True,
    }), encoding="utf-8")
    host._paths = paths
    review = host.read_review(active)
    assert review.review_id == "r1"
    assert paths["review_request"].is_file()


def test_host_rejects_review_for_another_session(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=2)
    host = backend(tmp_path)
    paths = host._paths_for(active.request.request_id)
    paths["root"].mkdir(parents=True)
    paths["completion"].write_text("{}", encoding="utf-8")
    paths["review"].parent.mkdir(parents=True)
    paths["review"].write_text(json.dumps({
        "request_id": "wrong", "run_id": active.run_id,
        "episode_id": 1, "scenario_instance_id": "S1",
    }), encoding="utf-8")
    host._paths = paths
    with pytest.raises(ExpertCollectionHostError, match="REVIEW_IDENTITY_MISMATCH"):
        host.read_review(active)


def test_host_forwards_manager_generation_and_epoch_to_child_launch():
    source = (Path(__file__).resolve().parents[1] / "expert_collection.py").read_text()
    assert 'f"reset_generation:={reset_generation}"' in source
    assert 'f"clock_epoch_id:={clock_epoch_id}"' in source


def test_host_escalates_cleanup_to_the_entire_launch_process_group():
    source = (Path(__file__).resolve().parents[1] / "expert_collection.py").read_text()
    assert "os.killpg(process.pid, signal.SIGKILL)" in source


def test_autonomous_seed_uses_durable_request_ordinal_not_process_generation():
    source = (Path(__file__).resolve().parents[1] / "expert_collection.py").read_text()
    assert "self.exploration_seed + request_ordinal - 1" in source
    assert "self.exploration_seed + reset_generation - 1" not in source


def test_shared_expert_command_exposes_host_and_operator_modes():
    import subprocess

    command = Path(__file__).resolve().parents[1] / "expert_collection.py"
    host = subprocess.run([sys.executable, str(command), "--host", "--help"],
                          check=True, capture_output=True, text=True)
    operator = subprocess.run([sys.executable, str(command), "--help"],
                              check=True, capture_output=True, text=True)
    assert "--review-root" in host.stdout and "--max-episodes" in host.stdout
    assert "--progress" in operator.stdout and "--scenario-manifest" in operator.stdout
