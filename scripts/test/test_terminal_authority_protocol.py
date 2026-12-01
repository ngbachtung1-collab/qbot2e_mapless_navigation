from dataclasses import asdict

import pytest

from core.episode_manager import TerminalAuthorityProtocol
from core.episode_manager import TerminalConfirmationGate, TerminalNotice
from test_terminal_gazebo_goal import vector


def test_authority_falls_back_transport_and_pose_as_a_pair(monkeypatch):
    import builtins
    from types import SimpleNamespace
    from core.episode_manager import _terminal_authority_bindings

    original = builtins.__import__
    fallback_node, fallback_pose = object(), object()

    def guarded(name, *args, **kwargs):
        if name == "gz.transport":
            return SimpleNamespace(Node=object())
        if name == "gz.msgs.pose_v_pb2":
            raise ModuleNotFoundError(name)
        if name == "gz.transport13":
            return SimpleNamespace(Node=fallback_node)
        if name == "gz.msgs10.pose_v_pb2":
            return SimpleNamespace(Pose_V=fallback_pose)
        return original(name, *args, **kwargs)

    _terminal_authority_bindings.cache_clear()
    try:
        monkeypatch.setattr(builtins, "__import__", guarded)
        assert _terminal_authority_bindings() == (fallback_node, fallback_pose)
    finally:
        _terminal_authority_bindings.cache_clear()


def arm(**updates):
    data = {"run_id": "run-a", "arm_id": "reset-a", "episode_id": 8,
            "scenario_instance_id": "scene", "robot_entity": "robot", "goal_entity": "goal",
            "goal_x": 1.0, "goal_y": 0.0, "goal_threshold_m": 0.15,
            "goal_pose_tolerance_m": 0.001, "max_goal_skew_ns": 100_000_000,
            "handshake_timeout_s": 5.0}
    data.update(updates)
    return data


def identity(**updates):
    data = {k: arm()[k] for k in ("run_id", "arm_id", "episode_id", "scenario_instance_id")}
    data.update(updates)
    return data


def proposal(outcome="GOAL"):
    return identity(event_id="event-1", outcome=outcome, evidence_ref="trainer:1",
                    observation_stamp_ns=2_000_000_000)


def test_lost_messages_retry_before_new_scene_is_permitted():
    source = TerminalAuthorityProtocol(producer_id="gazebo-evidence", receiver_id="trainer")
    assert source.start(arm(), receipt_monotonic_ns=10) is None
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    assert source.start(arm(), receipt_monotonic_ns=12)["kind"] == "armed"
    assert source.propose(proposal(), now=1.0) is None
    with pytest.raises(ValueError):
        source.start(arm(episode_id=9, arm_id="reset-b"), receipt_monotonic_ns=12)
    source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=13)
    notice_message = source.poll(now=2.0)
    source.observe_pose(vector(robot=(0.87, 0), sec=3), receipt_monotonic_ns=14)
    assert notice_message == source.poll(now=2.1)
    gate = TerminalConfirmationGate(episode_id=8, scenario_instance_id="scene",
                                    receiver_id="trainer", producer_id="gazebo-evidence", deadline=6.0)
    receipt = gate.receive(TerminalNotice(**notice_message["notice"]), now=2.2)
    confirmation = source.acknowledge(identity(receipt=asdict(receipt)), now=3.0)
    assert confirmation == source.poll(now=3.1)
    from core.episode_manager import ReceiptConfirmation, TerminalReceipt
    body = confirmation["confirmation"]
    returned = body["receipt"]
    gate.confirm(ReceiptConfirmation(TerminalReceipt(TerminalNotice(**returned["notice"]),
                                                       returned["receiver_id"]), body["producer_id"]), now=3.2)
    assert gate.admitted_outcome == "GOAL"
    committed = source.commit(identity(event_id="event-1"))
    assert committed == source.commit(identity(event_id="event-1"))
    assert source.start(arm(episode_id=9, arm_id="reset-b"), receipt_monotonic_ns=15) is None
    source.observe_pose(vector(robot=(0, 0), sec=4), receipt_monotonic_ns=16)
    assert source.start(arm(episode_id=9, arm_id="reset-b"), receipt_monotonic_ns=17)["kind"] == "armed"


@pytest.mark.parametrize("outcome", ["COLLISION", "TIMEOUT"])
def test_non_goal_terminal_preserves_original_evidence(outcome):
    source = TerminalAuthorityProtocol(producer_id="source", receiver_id="trainer")
    source.start(arm(), receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    notice = source.propose(proposal(outcome), now=1)
    assert notice["notice"]["evidence_ref"] == "trainer:1"


def test_missing_evidence_fails_closed_and_stale_episode_is_rejected():
    source = TerminalAuthorityProtocol(producer_id="source", receiver_id="trainer")
    source.start(arm(), receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    with pytest.raises(ValueError):
        source.propose({**proposal(), "arm_id": "old-reset"}, now=1)
    assert source.propose(proposal(), now=1) is None
    with pytest.raises(TimeoutError):
        source.poll(now=7)
    with pytest.raises(RuntimeError):
        source.start(arm(episode_id=9, arm_id="reset-b"), receipt_monotonic_ns=12)
