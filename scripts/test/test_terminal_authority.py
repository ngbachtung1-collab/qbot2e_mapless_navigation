import pytest

from core.episode_manager import TerminalAuthoritySession, TerminalCandidate
from core.episode_manager import TerminalConfirmationGate
from test_terminal_gazebo_goal import observer, vector


def authority():
    return TerminalAuthoritySession(goal_observer=observer(), producer_id="source",
                                    receiver_id="trainer", deadline=10,
                                    max_goal_skew_ns=100_000_000)


def candidate(outcome="GOAL", stamp=2_000_000_000):
    return TerminalCandidate("event-1", 8, "scene", outcome,
                             "trainer-terminal-evidence:1", stamp)


def test_goal_requires_matching_current_gazebo_pose_and_round_trip():
    source = authority()
    proposal = candidate()
    assert source.propose(proposal, now=1) is None
    source.observe_pose(vector(robot=(0.86, 0), sec=1), receipt_monotonic_ns=11)
    assert source.propose(proposal, now=2) is None
    source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=12)
    notice = source.propose(proposal, now=3)
    assert notice is not None and notice.evidence_ref.startswith("gazebo-pose-sha256:")
    gate = TerminalConfirmationGate(episode_id=8, scenario_instance_id="scene",
                                    receiver_id="trainer", producer_id="source", deadline=10)
    receipt = gate.receive(notice, now=4)
    gate.confirm(source.acknowledge(receipt, now=5), now=6)
    assert gate.admitted_outcome == "GOAL"


@pytest.mark.parametrize("outcome", ["COLLISION", "TIMEOUT"])
def test_collision_and_timeout_preserve_original_evidence_source(outcome):
    source = authority()
    notice = source.propose(candidate(outcome), now=1)
    assert notice.outcome == outcome
    assert notice.evidence_ref == "trainer-terminal-evidence:1"


def test_conflicting_or_wrong_scene_candidates_are_not_admitted():
    source = authority()
    with pytest.raises(ValueError):
        source.propose(TerminalCandidate("event", 9, "scene", "GOAL", "x", 1), now=1)
    assert source.propose(candidate(), now=1) is None
    with pytest.raises(ValueError):
        source.propose(candidate("COLLISION"), now=2)
    with pytest.raises(RuntimeError):
        source.propose(candidate(), now=3)


def test_missing_goal_evidence_expires_without_emitting_notice():
    source = authority()
    assert source.propose(candidate(), now=1) is None
    with pytest.raises(TimeoutError):
        source.propose(candidate(), now=11)
    assert source.producer is None
