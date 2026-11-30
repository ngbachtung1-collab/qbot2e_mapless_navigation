import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collection_session_manager import EpisodeReview
from collection_session_runtime import CollectionRuntimeError, CollectionSessionRuntime
from test_collection_session_manager import candidate, manager


def receipt(active):
    ready = active.coordinator.episode_handler.ready
    return {
        "schema_version": "expert-episode-completion-1.0", "run_id": active.run_id,
        "episode_id": ready.reset_generation, "scenario_instance_id": ready.scenario_instance_id,
        "terminated": True, "truncated": False, "terminal_reason": "GOAL",
    }


def review():
    return EpisodeReview("review-runtime", "operator", "GOAL", True)


def test_runtime_orders_real_terminal_before_review_and_tears_down(tmp_path):
    events = []
    subject = manager(tmp_path, target=1)
    runtime = CollectionSessionRuntime(
        manager=subject,
        launch=lambda active: events.append(("launch", active.run_id)),
        wait_terminal_receipt=lambda active: events.append(("receipt", active.run_id)) or receipt(active),
        read_review=lambda active: events.append(("review", active.run_id)) or review(),
        read_level_b_candidates=lambda active: events.append(("rows", active.run_id)) or [candidate(active, "row")],
        teardown=lambda active: events.append(("teardown", active.run_id)),
    )
    result = runtime.run_one(selector_config_id="uniform-v1", reset_seed=9)
    assert result.audit["accepted_transition_ids"] == ["row"]
    assert [name for name, _ in events] == ["launch", "receipt", "review", "rows", "teardown"]
    assert subject.accepted_count == 1


def test_runtime_forwards_explicit_scenario_to_manager(tmp_path):
    subject = manager(tmp_path, target=1)
    runtime = CollectionSessionRuntime(
        manager=subject, launch=lambda active: None,
        wait_terminal_receipt=receipt, read_review=lambda active: review(),
        read_level_b_candidates=lambda active: [candidate(active, "explicit-row")],
        teardown=lambda active: None,
    )
    result = runtime.run_one(scenario_instance_id="S2")
    assert result.audit["scenario_instance_id"] == "S2"


def test_runtime_rejects_non_review_and_still_tears_down(tmp_path):
    torn_down = []
    subject = manager(tmp_path)
    runtime = CollectionSessionRuntime(
        manager=subject, launch=lambda active: None,
        wait_terminal_receipt=receipt, read_review=lambda active: {"not": "review"},
        read_level_b_candidates=lambda active: [],
        teardown=lambda active: torn_down.append(active.run_id),
    )
    with pytest.raises(CollectionRuntimeError, match="EPISODE_REVIEW_TYPE_REQUIRED"):
        runtime.run_one(selector_config_id="uniform-v1", reset_seed=9)
    assert len(torn_down) == 1
