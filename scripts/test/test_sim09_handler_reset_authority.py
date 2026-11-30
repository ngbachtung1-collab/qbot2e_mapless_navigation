from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from sim09_handler_binding import load_binding
from sim09_handler_reset_authority import (
    Sim09HandlerAuthorityError,
    Sim09HandlerResetAuthority,
)


HANDOFF = ROOT / "dataset/scenario_design/results/handoff_approved"
MANIFEST = HANDOFF / "scenario_manifest.jsonl"
INDEX = HANDOFF / "scenario_handoff_index.json"
MATERIALIZATIONS = ROOT / "dataset/scenario_design/generated/materialization_index.json"


def _authority():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines() if line.strip()]
    row = next(item for item in rows if item["source_scenario_id"] == "S001")
    binding = load_binding(
        manifest_path=MANIFEST, handoff_index_path=INDEX,
        materialization_index_path=MATERIALIZATIONS,
        scenario_instance_id=row["scenario_instance_id"], purpose="PILOT",
    )
    return Sim09HandlerResetAuthority(binding)


def _scene(expected):
    return {
        **expected,
        "world_name": "lab",
        "scene_verified": True,
        "robot_pose_verified": True,
        "obstacle_poses_verified": True,
        "evidence_ref": "pose-info:sha256",
    }


def _sensor(pending):
    return {
        "request_id": pending.request.request_id,
        "scenario_instance_id": pending.scene_evidence["scenario_instance_id"],
        "configuration_hash": pending.scene_evidence["configuration_hash"],
        "catalog_hash": pending.scene_evidence["catalog_hash"],
        "reset_generation": pending.reset_generation,
        "clock_epoch_id": pending.clock_epoch_id,
        "world_name": "lab",
        "robot_pose_verified": True,
        "goal_observation_verified": True,
        "ready_receipt_monotonic_ns": 123,
        "evidence_ref": "sensor:123",
    }


def test_one_scene_prepare_then_one_bound_ready_token():
    authority = _authority()
    calls = []

    def prepare(expected):
        calls.append(expected)
        return _scene(expected)

    pending = authority.begin(episode_sequence=1, prepare_scene=prepare)
    assert len(calls) == 1
    assert pending.request.purpose == "PILOT"
    ready = authority.complete(_sensor(pending))
    assert ready.request_id == pending.request.request_id
    assert ready.reset_generation == 1
    assert ready.scene_verified and ready.goal_observation_verified
    assert authority.pending is None
    second = authority.begin(episode_sequence=2, prepare_scene=prepare)
    assert second.reset_generation == 2
    assert second.clock_epoch_id == "reset-2"
    assert second.request.request_id != ready.request_id


def test_concurrent_reset_and_unbound_sensor_fail_closed():
    authority = _authority()
    pending = authority.begin(episode_sequence=1, prepare_scene=_scene)
    with pytest.raises(Sim09HandlerAuthorityError, match="ALREADY_PENDING"):
        authority.begin(episode_sequence=2, prepare_scene=_scene)
    bad = _sensor(pending)
    bad["clock_epoch_id"] = "old-reset"
    with pytest.raises(Sim09HandlerAuthorityError, match="CLOCK_EPOCH_ID_MISMATCH"):
        authority.complete(bad)


def test_unverified_scene_never_arms_sensor_phase():
    authority = _authority()

    def unverified(expected):
        value = _scene(expected)
        value["obstacle_poses_verified"] = False
        return value

    with pytest.raises(Sim09HandlerAuthorityError, match="SCENE_NOT_VERIFIED"):
        authority.begin(episode_sequence=1, prepare_scene=unverified)
    assert authority.pending is None


def test_sim09_handler_path_disables_legacy_sampling_and_pose_batch():
    source = (ROOT / "scripts/tld3_episode_manager.py").read_text(encoding="utf-8")
    branch = source[source.index("def _begin_episode_reset"):source.index("def _begin_handler_episode_reset")]
    assert "if self._handler_reset_authority is not None:" in branch
    assert "self._begin_handler_episode_reset()" in branch
    handler = source[source.index("def _begin_handler_episode_reset"):source.index("def _activate_episode")]
    assert "self._sample_training_scenario" not in handler
    assert "self._apply_scenario_pose_batch" not in handler
    assert "prepare_scene=self._prepare_handler_scene" in handler


def test_readiness_only_gate_precedes_episode_activation():
    source = (ROOT / "scripts/tld3_episode_manager.py").read_text(encoding="utf-8")
    housekeeping = source[source.index("def _housekeeping(self)"):source.index("def _periodic_reset_wait")]
    ready_index = housekeeping.index("if self._handler_readiness_only:")
    activation_index = housekeeping.index("self._activate_episode()")
    assert ready_index < activation_index
    assert "self._next_episode_due = math.inf" in housekeeping
    assert "handler readiness-only verification complete" in housekeeping


def test_transition_capable_handler_requires_contact_enabled_world():
    source = (ROOT / "scripts/tld3_episode_manager.py").read_text(encoding="utf-8")
    assert "require_contact_system=not self._handler_readiness_only" in source


def test_handler_pilot_steps_cannot_enter_sim09_replay_or_training_artifacts():
    source = (ROOT / "scripts/tld3_train_node_sim09.py").read_text(encoding="utf-8")
    assert "def _handler_pilot_is_noncollecting" in source
    assert "replay_eligible = not self._handler_pilot_is_noncollecting()" in source
    callback = source[source.index("def _on_observation(self, message:"):source.index("def _write_trajectory_row")]
    assert "self._terminal_quarantine.stage(transition)" in callback
    assert "self._online_replay.add(transition)" not in callback
    admission = source[source.index("def _admit_confirmed_episode"):source.index("def _activate_episode")]
    assert "if not self._handler_pilot_is_noncollecting():" in admission
    assert "self._online_replay.add(transition)" in admission
    assert "if replay_eligible:\n            self._train_after_environment_step()" in source


def test_sim09_observation_override_preserves_handler_readiness_side_effect():
    source = (ROOT / "scripts/tld3_train_node_sim09.py").read_text(encoding="utf-8")
    callback = source[source.index("def _on_observation(self, message:"):source.index("def _write_trajectory_row")]
    latest_index = callback.index("self._latest_observation_receipt = now")
    readiness_index = callback.index("self._record_handler_observation(message, now)")
    inactive_return_index = callback.index("if not self._episode_active")
    assert latest_index < readiness_index < inactive_return_index


def test_holdout_purpose_is_bound_and_active_eval_is_narrowly_scoped():
    source = (ROOT / "scripts/tld3_episode_manager.py").read_text(encoding="utf-8")
    assert 'self.declare_parameter("handler_scenario_purpose", "PILOT")' in source
    assert "purpose=self._handler_scenario_purpose" in source
    assert 'self._runtime_label == "simulation-09-eval"' in source
    assert 'self._handler_scenario_purpose == "EVAL"' in source
    assert "active read-only handler execution is permitted only for simulation-09-eval/EVAL" in source
