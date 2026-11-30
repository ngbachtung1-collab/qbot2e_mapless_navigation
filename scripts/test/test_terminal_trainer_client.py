import pytest

from terminal_authority_protocol import TerminalAuthorityProtocol
from terminal_trainer_client import TerminalTrainerClient
from test_terminal_authority_protocol import arm
from test_terminal_gazebo_goal import vector


@pytest.mark.parametrize("outcome", ["GOAL", "COLLISION", "TIMEOUT"])
def test_lost_packets_retry_until_both_sides_commit(outcome):
    client = TerminalTrainerClient(arm(), now=0)
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    request = client.outgoing(now=0.1)
    assert source.start(request["data"], receipt_monotonic_ns=10) is None
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    source.start(request["data"], receipt_monotonic_ns=12)  # drop first armed response
    client.receive(source.start(client.outgoing(now=0.2)["data"], receipt_monotonic_ns=13), now=0.2)
    assert client.state == "ACTIVE"
    if outcome == "GOAL":
        source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=14)
    client.begin_terminal(event_id="terminal-1", outcome=outcome, evidence_ref="trainer:1",
                          observation_stamp_ns=2_000_000_000, now=1)
    source.propose(client.outgoing(now=1.1)["data"], now=1.1)  # drop first notice
    client.receive(source.poll(now=1.2), now=1.2)
    assert client.admitted_outcome is None
    source.acknowledge(client.outgoing(now=1.3)["data"], now=1.3)  # drop first confirmation
    client.receive(source.poll(now=1.4), now=1.4)
    assert client.admitted_outcome is None
    source.commit(client.outgoing(now=1.5)["data"])  # drop first commit acknowledgement
    client.receive(source.commit(client.outgoing(now=1.6)["data"]), now=1.6)
    assert client.admitted_outcome == outcome


def test_other_episode_messages_are_ignored_and_timeout_fails_closed():
    client = TerminalTrainerClient(arm(), now=0)
    assert client.receive({"kind": "armed", "run_id": "other"}, now=1) is False
    assert client.state == "WAIT_ARM"
    with pytest.raises(TimeoutError):
        client.outgoing(now=6)
    assert client.state == "FAILED" and client.admitted_outcome is None


def test_goal_notice_without_gazebo_evidence_cannot_admit():
    client = TerminalTrainerClient(arm(), now=0)
    client.receive({"kind": "armed", **client._identity()}, now=0.1)
    client.begin_terminal(event_id="terminal-1", outcome="GOAL", evidence_ref="trainer:1",
                          observation_stamp_ns=2_000_000_000, now=1)
    notice = {"event_id": "terminal-1", "episode_id": 8, "scenario_instance_id": "scene",
              "outcome": "GOAL", "evidence_ref": "trainer:1"}
    with pytest.raises(ValueError):
        client.receive({"kind": "notice", **client._identity(), "notice": notice}, now=2)
    assert client.state == "FAILED" and client.admitted_outcome is None


def test_gazebo_goal_signal_arrives_before_candidate_and_repeats_until_handled():
    client = TerminalTrainerClient(arm(), now=0)
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    source.start(client.outgoing(now=0.1)["data"], receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    client.receive(source.start(client.outgoing(now=0.1)["data"], receipt_monotonic_ns=12), now=0.1)
    source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=13)
    event = source.poll(now=0.2)
    assert event["kind"] == "goal_seen"
    assert client.receive(event, now=0.2)
    assert client.goal_signal["center_distance_m"] == pytest.approx(0.14)
    assert source.poll(now=0.3) == event
    source.observe_pose(vector(robot=(.9, 0), sec=3), receipt_monotonic_ns=14)
    assert client.receive(source.poll(now=.4), now=.4)
    assert client.goal_signal["source_stamp_ns"] == 3_000_000_000
    assert client.receive(event, now=.5)
    assert client.goal_signal["source_stamp_ns"] == 3_000_000_000


def test_lost_active_authority_heartbeat_fails_closed():
    client = TerminalTrainerClient(arm(), now=0)
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    source.start(client.outgoing(now=0.1)["data"], receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=500_000_000)
    client.receive(source.start(client.outgoing(now=0.1)["data"], receipt_monotonic_ns=500_000_001), now=0.1)
    heartbeat = source.poll(now=1.0)
    assert heartbeat["kind"] == "heartbeat"
    client.receive(heartbeat, now=1.0)
    assert client.outgoing(now=5.9) is None
    assert source.poll(now=6.0) is None  # authority process lives, but Gazebo pose is stale
    with pytest.raises(TimeoutError, match="heartbeat"):
        client.outgoing(now=6.1)
    assert client.state == "FAILED" and client.admitted_outcome is None


def test_goal_disagreement_retains_source_pose_for_inspection():
    client = TerminalTrainerClient(arm(), now=0)
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    source.start(client.outgoing(now=0.1)["data"], receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0.5, 0), sec=1), receipt_monotonic_ns=11)
    client.receive(source.start(client.outgoing(now=0.2)["data"], receipt_monotonic_ns=12), now=0.2)
    client.begin_terminal(event_id="terminal-1", outcome="GOAL", evidence_ref="trainer:1",
                          observation_stamp_ns=2_000_000_000, now=1)
    assert source.propose(client.outgoing(now=1.1)["data"], now=1.1) is None
    status = source.poll(now=1.2)
    assert status["kind"] == "awaiting_goal"
    client.receive(status, now=1.2)
    assert client.latest_gazebo_pose["center_distance_m"] == pytest.approx(0.5)
    assert client.admitted_outcome is None
