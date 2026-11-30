from pathlib import Path
import hashlib
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_handler_runtime import (EpisodeHandler, EpisodeHandlerError, EpisodeState, KeyGate,
                                     ObservationEvidence, ObservedCommandEvidence)
from episode_terminal_contract import TerminalEvidence
from episode_artifact_reader import EpisodeArtifactError, reconstruct_history, verify_episode_artifacts
from scenario_handler_runtime import ScenarioReady


def ready():
    return ScenarioReady("request", "SCN", "hash", 3, "lab", (0, 0, 0), (1, 1),
                         True, True, True, True, "reset-3", 1, "fixture")


def observation(number):
    return ObservationEvidence(f"obs-{number}", number, number, "reset-3", (0.0,) * 22, f"depth-{number}")


def test_expert_keyup_cannot_authorize_new_ticket(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "EXPERT", "run")
    handler.add_initial_observation(observation(1))
    with pytest.raises(EpisodeHandlerError, match="KEY_GATE"):
        handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=10, end_stamp_ns=20,
                             command_applied_verified=True, key_gate=KeyGate("key", 0, 15),
                             command_evidence_ref="cmd-1")
    ticket = handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=10, end_stamp_ns=14,
                                  command_applied_verified=True, key_gate=KeyGate("key", 0, 15),
                                  command_evidence_ref="cmd-2")
    row = handler.complete_action(observation(21), reward_total=1, reward_components={"progress": 1})
    assert ticket.transition_id == row["transition_id"]
    assert row["replay_eligible"] is True
    assert row["scenario_instance_id"] == "SCN"
    # Legacy fixture tokens lack the new catalog projections.  The handler
    # preserves that absence rather than fabricating a classification.
    assert row["scenario_source_id"] == ""
    assert row["scenario_family_id"] == ""


def test_holdout_inference_is_never_replay_eligible(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "INFERENCE", "run")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=2, end_stamp_ns=3,
                         command_applied_verified=True, command_evidence_ref="cmd-1")
    row = handler.complete_action(observation(4), reward_total=0, reward_components={})
    assert row["replay_eligible"] is False
    assert row["eligibility_reason"] == "INFERENCE_READ_ONLY"


def test_terminal_end_is_exactly_once(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "run")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=2, end_stamp_ns=3,
                         command_applied_verified=True, command_evidence_ref="cmd-1")
    handler.complete_action(observation(4), reward_total=0, reward_components={}, terminated=True, outcome="GOAL")
    assert handler.state is EpisodeState.CLOSED
    assert handler.end(outcome="COLLISION", terminated=True, truncated=False)["outcome"] == "GOAL"
    checksums = json.loads((tmp_path / "run" / "checksum_manifest.json").read_text())
    assert checksums["sha256"]["episode_end.json"] == hashlib.sha256(
        (tmp_path / "run" / "episode_end.json").read_bytes()
    ).hexdigest()
    assert verify_episode_artifacts(tmp_path / "run")["run_id"] == "run"
    assert reconstruct_history(tmp_path / "run", step_index=0, history_length=9) == ["obs-1"]
    (tmp_path / "run" / "episode_end.json").write_text("{}\n")
    with pytest.raises(EpisodeArtifactError, match="CHECKSUM_MISMATCH"):
        verify_episode_artifacts(tmp_path / "run")


def test_terminal_evidence_requires_source_outcome_and_preserves_flags(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "terminal-evidence")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=2, end_stamp_ns=3,
                         command_applied_verified=True, command_evidence_ref="cmd-1")
    evidence = TerminalEvidence(goal_reached=True, collision_geometric=True, source_ref="geometry:1")
    row = handler.complete_action(observation(4), reward_total=-20, reward_components={"terminal": -20},
                                  terminated=True, outcome="COLLISION", terminal_evidence=evidence)
    assert row["terminal_evidence"]["goal_reached"] is True
    assert row["terminal_evidence"]["collision_geometric"] is True


def test_terminal_evidence_cannot_be_silently_misclassified(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "bad-terminal")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=2, end_stamp_ns=3,
                         command_applied_verified=True, command_evidence_ref="cmd-1")
    with pytest.raises(EpisodeHandlerError, match="TERMINAL_EVIDENCE_RESULT_MISMATCH"):
        handler.complete_action(observation(4), reward_total=0, reward_components={}, terminated=True,
                                outcome="GOAL", terminal_evidence=TerminalEvidence(collision_contact=True))


def test_history_is_source_contiguous_and_tamper_is_rejected(tmp_path):
    handler = EpisodeHandler(tmp_path, history_length=9)
    handler.accept_ready(ready(), "FREE_EXPLORE", "history")
    def chronological_observation(number):
        return ObservationEvidence(f"obs-{number}", number * 100, number * 10 + 2,
                                   "reset-3", (0.0,) * 22, f"depth-{number}")
    handler.add_initial_observation(chronological_observation(1))
    for number in range(2, 11):
        handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=number * 10,
                             end_stamp_ns=number * 10 + 1, command_applied_verified=True,
                             command_evidence_ref=f"cmd-{number}")
        handler.complete_action(chronological_observation(number), reward_total=0, reward_components={})
    handler.abort("HISTORY_TEST_COMPLETE")
    assert reconstruct_history(tmp_path / "history", step_index=8, history_length=9) == [f"obs-{n}" for n in range(1, 10)]
    observations = tmp_path / "history" / "observations_index.json"
    rows = json.loads(observations.read_text())
    rows[3]["ref"] = "wrong-ref"
    observations.write_text(json.dumps(rows))
    with pytest.raises(EpisodeArtifactError, match="CHECKSUM_MISMATCH"):
        reconstruct_history(tmp_path / "history", step_index=8, history_length=9)


def test_abort_discards_pending_action_without_fabricating_transition(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "pending-abort")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(.1, 0), applied=(.1, 0), start_stamp_ns=2, end_stamp_ns=3,
                         command_applied_verified=True, command_evidence_ref="cmd")
    end = handler.abort("SHUTDOWN")
    assert end["outcome"] == "ABORTED"
    assert end["transition_count"] == 0
    assert end["pending_action_disposition"] == "DISCARDED_NO_CAUSAL_SUCCESSOR"
    events = json.loads((tmp_path / "pending-abort" / "state_events.json").read_text())
    assert any(event["event"] == "PENDING_ACTION_DISCARDED" for event in events)


def test_integrity_fault_is_error_not_timeout_or_abort(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "PILOT", "integrity-fault")
    handler.add_initial_observation(observation(1))
    end = handler.fail_integrity("COMMAND_EVIDENCE_STREAM_LOST")
    assert end["outcome"] == "ERROR"
    assert end["terminated"] is False and end["truncated"] is False


def test_pilot_zero_action_requires_matching_observer_evidence(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "PILOT", "zero-action")
    handler.add_initial_observation(observation(1))
    observed = ObservedCommandEvidence(
        ref="teleop-command:7", sequence=7, timestamp_ns=3,
        clock_domain="STEADY_MONOTONIC_NS", linear_x_mps=0.0, angular_z_radps=0.0)
    ticket = handler.issue_observed_action(
        requested=(0.0, 0.0), observed=observed, start_stamp_ns=2, end_stamp_ns=4)
    row = handler.complete_action(observation(5), reward_total=0.0, reward_components={})
    assert ticket.command_applied_verified is True
    assert row["command_evidence_ref"] == "teleop-command:7"
    assert row["command_applied"] == (0.0, 0.0)
    assert row["replay_eligible"] is False
    assert row["eligibility_reason"] == "INFERENCE_READ_ONLY"


def test_observed_action_rejects_value_and_clock_domain_mismatch(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "PILOT", "reject-action")
    handler.add_initial_observation(observation(1))
    wrong_value = ObservedCommandEvidence("cmd:1", 1, 3, "STEADY_MONOTONIC_NS", 0.1, 0.0)
    with pytest.raises(EpisodeHandlerError, match="OBSERVED_COMMAND_MISMATCH"):
        handler.issue_observed_action(
            requested=(0.0, 0.0), observed=wrong_value, start_stamp_ns=2, end_stamp_ns=4)
    wrong_clock = ObservedCommandEvidence("cmd:2", 2, 3, "ROS_HEADER", 0.0, 0.0)
    with pytest.raises(EpisodeHandlerError, match="COMMAND_CLOCK_DOMAIN_MISMATCH"):
        handler.issue_observed_action(
            requested=(0.0, 0.0), observed=wrong_clock, start_stamp_ns=2, end_stamp_ns=4)


def test_bare_verified_boolean_does_not_make_transition_eligible(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "bare-boolean")
    handler.add_initial_observation(observation(1))
    handler.issue_action(requested=(0.1, 0.0), applied=(0.1, 0.0),
                         start_stamp_ns=2, end_stamp_ns=3, command_applied_verified=True)
    row = handler.complete_action(observation(4), reward_total=0.0, reward_components={})
    assert row["replay_eligible"] is False
    assert row["command_evidence_ref"] is None


def test_pilot_can_verify_consequence_without_fabricating_reward_or_transition(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "PILOT", "pilot-check")
    handler.add_initial_observation(observation(1))
    observed = ObservedCommandEvidence("cmd:9", 9, 3, "STEADY_MONOTONIC_NS", 0.0, 0.0)
    handler.issue_observed_action(
        requested=(0.0, 0.0), observed=observed, start_stamp_ns=2, end_stamp_ns=4)
    check = handler.verify_action_consequence(observation(5))
    end = handler.abort("ZERO_ACTION_SMOKE_COMPLETE")
    assert check["causal_consequence_verified"] is True
    assert check["transition_committed"] is False
    assert "reward_total" not in check
    assert end["transition_count"] == 0
    assert end["action_check_count"] == 1
    persisted = json.loads((tmp_path / "pilot-check" / "action_checks.json").read_text())
    assert len(persisted) == 1
    assert persisted[0]["command_evidence_ref"] == check["command_evidence_ref"]
    assert persisted[0]["command_applied"] == [0.0, 0.0]


def test_action_check_is_forbidden_for_data_producing_controller(tmp_path):
    handler = EpisodeHandler(tmp_path)
    handler.accept_ready(ready(), "FREE_EXPLORE", "not-pilot")
    handler.add_initial_observation(observation(1))
    observed = ObservedCommandEvidence("cmd:10", 10, 3, "STEADY_MONOTONIC_NS", 0.0, 0.0)
    handler.issue_observed_action(
        requested=(0.0, 0.0), observed=observed, start_stamp_ns=2, end_stamp_ns=4)
    with pytest.raises(EpisodeHandlerError, match="ONLY_VALID_FOR_PILOT"):
        handler.verify_action_consequence(observation(5))
