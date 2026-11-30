from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from episode_terminal_contract import TerminalEvidence, classify_terminal


def test_collision_wins_over_simultaneous_goal_and_flags_are_preserved():
    result = classify_terminal(TerminalEvidence(goal_reached=True, collision_geometric=True,
                                                 source_ref="collision:1", timestamp_ns=5))
    assert result["outcome"] == "COLLISION"
    assert result["terminated"] is True
    assert result["event_evidence"]["goal_reached"] is True
    assert result["event_evidence"]["collision_geometric"] is True


def test_timeout_is_truncation_not_terminal_reward_logic():
    result = classify_terminal(TerminalEvidence(timeout_limit=True))
    assert result["outcome"] == "TIMEOUT"
    assert result["truncated"] is True
    assert result["reward_status"] == "AUTHORITATIVE_EXISTING_REWARD_CALLER_REQUIRED"


def test_abort_and_integrity_fault_are_not_reclassified_as_timeout():
    assert classify_terminal(TerminalEvidence(manual_abort=True, timeout_limit=True))["outcome"] == "ABORTED"
    assert classify_terminal(TerminalEvidence(data_integrity_fault=True, goal_reached=True))["outcome"] == "ERROR"
