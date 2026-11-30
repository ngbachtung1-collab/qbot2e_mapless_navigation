from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collection_session_manager import CollectionSessionError, CollectionSessionManager, EpisodeReview
from episode_handler_runtime import EpisodeHandler
from scenario_handler_runtime import CatalogAdapter, ScenarioHandler


class Backend:
    def prepare(self, record, generation, epoch, request):
        return {
            "world_name": "lab", "scene_verified": True, "robot_pose_verified": True,
            "obstacle_poses_verified": True, "goal_observation_verified": True,
            "robot_start_pose_world": [0, 0, 0], "goal_world_xy": [1, 1],
            "evidence_ref": f"fixture:{record['scenario_instance_id']}",
            "ready_receipt_monotonic_ns": generation,
        }


def manager(tmp_path, *, target=2):
    catalog = tmp_path / "catalog.jsonl"
    rows = [
        {"scenario_instance_id": "S1", "configuration_hash": "a", "primary_family": "OPEN_GOAL_APPROACH",
         "partition": "TRAIN_POOL", "start": {}, "goal": {}, "obstacles": [], "schema_version": "1"},
        {"scenario_instance_id": "S2", "configuration_hash": "b", "primary_family": "LATERAL_OBSTRUCTION",
         "partition": "TRAIN_POOL", "start": {}, "goal": {}, "obstacles": [], "schema_version": "1"},
    ]
    catalog.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    handler = ScenarioHandler(CatalogAdapter(catalog), Backend())
    return CollectionSessionManager(
        scenario_handler=handler,
        episode_handler_factory=lambda: EpisodeHandler(tmp_path / "episode_artifacts"),
        purpose="EXPERT", session_id="expert-session", target=target,
        artifact_root=tmp_path / "banks",
    )


def candidate(active, transition_id):
    ready = active.coordinator.episode_handler.ready
    return {
        "transition_id": transition_id, "origin": "EXPERT_KEYBOARD",
        "accepted": True, "replay_eligible": True,
        "run_id": active.run_id, "episode_id": ready.reset_generation,
        "scenario_instance_id": ready.scenario_instance_id,
        "source_ledger_row_id": f"la-{transition_id}", "level_a_row_sha256": "hash-" + transition_id,
    }


def close_goal(active):
    active.coordinator.episode_handler.end(outcome="GOAL", terminated=True, truncated=False)


def review():
    return EpisodeReview("review-1", "operator-code", "GOAL", True)


def test_manager_connects_existing_handler_and_enforces_chronological_quota_boundary(tmp_path):
    subject = manager(tmp_path, target=2)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=7)
    assert active.coordinator.episode_handler.ready.scenario_instance_id in {"S1", "S2"}
    close_goal(active)
    audit = subject.review_closed_episode(
        review=review(), level_b_candidates=[candidate(active, "t1"), candidate(active, "t2"), candidate(active, "t3")],
    )
    assert audit["accepted_transition_ids"] == ["t1", "t2"]
    assert audit["not_admitted"] == [{"transition_id": "t3", "reason": "QUOTA_BOUNDARY"}]
    assert subject.status()["status"] == "QUOTA_REACHED"
    frozen = subject.freeze()
    assert frozen["transition_ids"] == ["t1", "t2"]
    assert Path(frozen["manifest_path"]).is_file()
    assert subject.status()["status"] == "FROZEN"


def test_manager_allows_explicit_certified_train_pool_scenario(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(scenario_instance_id="S2")
    assert active.coordinator.episode_handler.ready.scenario_instance_id == "S2"
    assert active.request.requested_scenario_instance_id == "S2"
    assert active.request.selector_config_id is None


def test_manager_requires_exactly_one_selection_mode(tmp_path):
    subject = manager(tmp_path)
    with pytest.raises(CollectionSessionError, match="EXACT_SCENARIO_XOR_SELECTOR_REQUIRED"):
        subject.start_next_episode(reset_seed=1)
    with pytest.raises(CollectionSessionError, match="EXACT_SCENARIO_XOR_SELECTOR_REQUIRED"):
        subject.start_next_episode(
            selector_config_id="uniform-v1", reset_seed=1, scenario_instance_id="S1")


def test_expert_review_admits_operator_approved_collision_demonstration(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=3)
    active.coordinator.episode_handler.end(outcome="COLLISION", terminated=True, truncated=False)
    audit = subject.review_closed_episode(
        review=EpisodeReview("review-2", "operator-code", "COLLISION", True),
        level_b_candidates=[candidate(active, "rejected")],
    )
    assert subject.accepted_count == 1
    assert subject.active is None
    assert audit["accepted_transition_ids"] == ["rejected"]


def test_manager_refuses_freeze_before_exact_target(tmp_path):
    subject = manager(tmp_path, target=2)
    with pytest.raises(CollectionSessionError, match="EXACT_QUOTA_REQUIRED_TO_FREEZE"):
        subject.freeze()


def test_manager_resumes_hash_bound_progress_without_reusing_ordinal(tmp_path):
    subject = manager(tmp_path, target=2)
    first = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=3)
    close_goal(first)
    subject.review_closed_episode(
        review=review(), level_b_candidates=[candidate(first, "t1")])

    resumed = manager(tmp_path, target=2)
    assert resumed.accepted_count == 1
    assert resumed.next_episode_ordinal == 2
    second = resumed.start_next_episode(selector_config_id="uniform-v1", reset_seed=4)
    assert second.ordinal == 2
    assert second.request.request_id.endswith("000002")
    close_goal(second)
    resumed.review_closed_episode(
        review=review(), level_b_candidates=[candidate(second, "t2")])
    assert resumed.freeze()["transition_ids"] == ["t1", "t2"]


def test_manager_persists_selected_scenario_when_setup_fails(tmp_path):
    subject = manager(tmp_path)
    subject.scenario_handler.backend.prepare = lambda *args: (_ for _ in ()).throw(
        RuntimeError("transient setup failure"))
    with pytest.raises(RuntimeError, match="transient setup failure"):
        subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=3)
    resumed = manager(tmp_path)
    assert resumed.next_episode_ordinal == 2
    progress = json.loads(subject._progress_path.read_text(encoding="utf-8"))
    failure = progress["episode_audit"][-1]
    assert failure["setup_status"] == "FAILED_BEFORE_READY"
    assert failure["scenario_instance_id"] in {"S1", "S2"}


def test_manager_refuses_progress_from_different_target(tmp_path):
    subject = manager(tmp_path, target=2)
    first = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=3)
    close_goal(first)
    subject.review_closed_episode(
        review=review(), level_b_candidates=[candidate(first, "t1")])
    with pytest.raises(CollectionSessionError, match="COLLECTION_STATE_IDENTITY_MISMATCH"):
        manager(tmp_path, target=3)


def test_terminal_receipt_closes_active_handler_before_review(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=4)
    receipt = {
        "schema_version": "expert-episode-completion-1.0",
        "run_id": active.run_id,
        "episode_id": active.coordinator.episode_handler.ready.reset_generation,
        "scenario_instance_id": active.coordinator.episode_handler.ready.scenario_instance_id,
        "terminated": True, "truncated": False, "terminal_reason": "GOAL",
    }
    end = subject.close_active_from_terminal_receipt(receipt)
    assert end["outcome"] == "GOAL"
    audit = subject.review_closed_episode(
        review=review(), level_b_candidates=[candidate(active, "receipt-row")])
    assert audit["accepted_transition_ids"] == ["receipt-row"]


def test_terminal_receipt_refuses_identity_or_nonterminal_mismatch(tmp_path):
    subject = manager(tmp_path)
    active = subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=4)
    bad = {
        "schema_version": "expert-episode-completion-1.0", "run_id": "wrong",
        "episode_id": active.coordinator.episode_handler.ready.reset_generation,
        "scenario_instance_id": active.coordinator.episode_handler.ready.scenario_instance_id,
        "terminated": False, "truncated": False, "terminal_reason": "NONE",
    }
    with pytest.raises(CollectionSessionError, match="TERMINAL_RECEIPT_RUN_ID_MISMATCH"):
        subject.close_active_from_terminal_receipt(bad)


def test_abandon_active_episode_closes_without_admitting_candidates(tmp_path):
    subject = manager(tmp_path)
    subject.start_next_episode(selector_config_id="uniform-v1", reset_seed=4)
    audit = subject.abandon_active_episode(reason="TERMINAL_RECEIPT_TIMEOUT")
    assert audit["setup_status"] == "FAILED_AFTER_READY"
    assert audit["handler_end"]["outcome"] == "ERROR"
    assert subject.active is None
    assert subject.accepted_count == 0
