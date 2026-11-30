import json
from pathlib import Path
import sys


SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

from expert_collection_operator import (  # noqa: E402
    approved_scenarios,
    collision_transition_evidence,
    evidence,
    next_session_id,
    skipped_scenarios,
)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_goal_or_collision_quality_review_marks_scenario_handled(tmp_path: Path) -> None:
    write_json(tmp_path / "good.review.json", {
        "scenario_instance_id": "GOOD", "outcome": "GOAL", "expert_quality_approved": True,
    })
    write_json(tmp_path / "collision.review.json", {
        "scenario_instance_id": "BAD", "outcome": "COLLISION", "expert_quality_approved": True,
    })
    assert approved_scenarios(tmp_path) == {"GOOD", "BAD"}


def test_skip_and_session_identity_are_persistent(tmp_path: Path) -> None:
    sessions = tmp_path / "expert_sessions"
    (sessions / "expert-ext-v165:EXPERT:000001").mkdir(parents=True)
    assert next_session_id(tmp_path) == "expert-ext-v166"
    skip = tmp_path / "operator_skips.jsonl"
    skip.write_text(json.dumps({"scenario_instance_id": "SKIP_ME"}) + "\n", encoding="utf-8")
    assert skipped_scenarios(skip) == {"SKIP_ME"}


def test_status_counts_only_recorder_eligible_rows_and_verified_goal(tmp_path: Path) -> None:
    root = tmp_path / "run"
    level_b = root / "level_b.jsonl"
    level_b.parent.mkdir(parents=True)
    level_b.write_text(
        json.dumps({"accepted": True, "replay_eligible": True}) + "\n"
        + json.dumps({"accepted": False, "replay_eligible": False}) + "\n",
        encoding="utf-8",
    )
    completion = root / "completion.json"
    write_json(completion, {"terminal_reason": "GOAL", "terminated": True})
    result = evidence({"level_b": level_b, "completion": completion})
    assert result == {
        "recorded": 2,
        "accepted": 1,
        "goal_reached": True,
        "collision_reached": False,
        "terminal_reason": "GOAL",
    }


def test_collision_receipt_does_not_invent_a_collision_reward_transition(tmp_path: Path) -> None:
    level_b = tmp_path / "level_b.jsonl"
    level_b.write_text("", encoding="utf-8")
    level_a = tmp_path / "level_a.jsonl"
    level_a.write_text(json.dumps({"terminal_reason": "NONE", "terminated": False}) + "\n")
    assert collision_transition_evidence({"level_b": level_b}) == {
        "recorded": False, "collision_reward_component": None}
    level_a.write_text(json.dumps({"terminal_reason": "COLLISION", "terminated": True,
                                   "reward_components": {"collision": -20.0}}) + "\n")
    assert collision_transition_evidence({"level_b": level_b}) == {
        "recorded": True, "collision_reward_component": -20.0}
