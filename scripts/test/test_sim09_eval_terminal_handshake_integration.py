"""Held-out evaluation reports a terminal result only after confirmation."""
from collections import deque
import json
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from terminal_authority_protocol import TerminalAuthorityProtocol
from terminal_trainer_client import TerminalTrainerClient
from tld3_eval_node_sim09 import TLD3Simulation09EvaluationNode as Evaluator
from tld3_training_core import RewardConfig
from unified_ledger import AppendOnlyLedger
from test_terminal_authority_protocol import arm
from test_terminal_gazebo_goal import vector
from test_sim09_terminal_handshake_integration import message


@pytest.mark.parametrize("outcome", ["GOAL", "COLLISION", "TIMEOUT"])
def test_evaluation_terminal_remains_pending_until_authority_commits(tmp_path, outcome):
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    now = time.monotonic()
    client = TerminalTrainerClient(arm(), now=now)
    source.start(client.outgoing(now=now)["data"], receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    client.receive(source.start(client.outgoing(now=now)["data"], receipt_monotonic_ns=12), now=now)
    if outcome == "GOAL":
        source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=13)
    scenario = NS(scenario_id="S001", category="OPEN_GOAL_APPROACH")
    episode = NS(episode_id=8, scenario=scenario, transitions=[])
    collision = {"reason": None}
    commands = []
    node = NS(
        _episode_active=True, _current_episode=episode,
        _record_handler_observation=lambda *args: None,
        _terminal_client=client, _terminal_failed=False,
        _terminal_goal_wait_deadline=None, _terminal_goal_max_skew_s=0.2,
        _terminal_pending_outcome=None,
        _previous_state=None, _previous_action=None, _previous_goal_distance=None,
        _history=deque(maxlen=9), _history_length=9,
        _current_dynamic_distance=lambda: None,
        _choose_eval_action=lambda: np.zeros(2, dtype=np.float32),
        _collision_reason_now=lambda: collision["reason"],
        _max_steps=10 if outcome == "TIMEOUT" else 100,
        _goal_threshold=0.15, _reward_config=RewardConfig(),
        _step_penalty=0.0, _depth_near_range=0.15, _depth_far_range=6.0,
        _static_collision_distance=0.15, _static_safe_distance=0.85,
        _static_proximity_max_penalty=0.0,
        _write_trajectory=lambda *args: None, _publish_stop=lambda reason: None,
        _send_terminal_command=commands.append, _log=lambda *args: None,
        _terminal_audit=AppendOnlyLedger(tmp_path / "evaluation_terminal_handshakes.jsonl"),
        _ledger_run_id="eval-a", _episode_id=8,
        _finish_episode=lambda result: setattr(node, "finished_outcome", result),
        _terminal_fail=lambda reason: (_ for _ in ()).throw(AssertionError(reason)),
    )
    node._admit_confirmed_episode = lambda: Evaluator._admit_confirmed_episode(node)
    for step in range(10):
        Evaluator._on_observation(node, message(1_000_000_000 + step * 100_000_000, 1.0))
    if outcome == "COLLISION":
        collision["reason"] = "boundary:east"
    Evaluator._on_observation(node, message(2_000_000_000, 0.14 if outcome == "GOAL" else 1.0))
    assert commands[-1]["kind"] == "candidate" and not hasattr(node, "finished_outcome")
    notice = source.propose(commands[-1]["data"], now=time.monotonic())
    Evaluator._on_terminal_authority_event(node, NS(data=json.dumps(notice)))
    confirmation = source.acknowledge(commands[-1]["data"], now=time.monotonic())
    Evaluator._on_terminal_authority_event(node, NS(data=json.dumps(confirmation)))
    assert commands[-1]["kind"] == "commit" and not hasattr(node, "finished_outcome")
    Evaluator._on_terminal_authority_event(node, NS(data=json.dumps(source.commit(commands[-1]["data"]))))
    assert node.finished_outcome == {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout"}[outcome]
    audit = json.loads((tmp_path / "evaluation_terminal_handshakes.jsonl").read_text())
    assert audit["status"] == "CONFIRMED" and audit["replay_admitted"] is False
