"""The evaluator must feed reset observations into the readiness gate."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from episode_readiness_gate import EpisodeReadinessGate, OdomSample
from tld3_episode_manager import TLD3EpisodeManager
from tld3_eval_node_sim09 import TLD3Simulation09EvaluationNode


def test_evaluator_observation_completes_reset_gate_before_episode_starts():
    now = time.monotonic_ns()
    gate = EpisodeReadinessGate(
        odom_tolerance_m=0.2, yaw_tolerance_rad=0.25,
        goal_distance_tolerance_m=0.35,
    )
    gate.arm(reset_generation=1, clock_epoch_id="epoch-1", armed_at_ns=now - 1000)
    gate.observe_odom(OdomSample(1, now - 900, 0.0, 0.0, 0.0))
    gate.publish_goal(1.0, 0.0, now - 800)
    node = SimpleNamespace(
        _handler_readiness_gate=gate, _reset_pending=True, _episode_active=False,
        _current_episode=None, _handler_observation_gate_diag_logged=False,
        _header_stamp_ns=TLD3EpisodeManager._header_stamp_ns,
        _log=lambda *args: None,
    )
    node._record_handler_observation = lambda message, receipt: (
        TLD3EpisodeManager._record_handler_observation(node, message, receipt)
    )
    observation = SimpleNamespace(
        vector=[0.0] * 22, goal_distance_m=1.0,
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
    )

    TLD3Simulation09EvaluationNode._on_observation(node, observation)

    assert gate.evidence()["observation_source_stamp_ns"] == 1_000_000_000
    assert node._latest_observation is observation
