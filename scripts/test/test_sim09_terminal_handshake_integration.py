"""Exercise the real Sim09 transition callback through a complete handshake."""
from collections import deque
import json
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from terminal_authority_protocol import TerminalAuthorityProtocol
from terminal_episode_quarantine import EpisodeQuarantine
from terminal_trainer_client import TerminalTrainerClient
from s8_runtime_scenario import ApprovedPoolSampler
from core.replay_buffer import OnlineSequenceReplayBuffer
from tld3_training_core import RewardConfig
from tld3_training_core import Transition
from tld3_train_node_sim09 import TLD3Simulation09TrainingNode as Trainer
from unified_ledger import AppendOnlyLedger
from test_terminal_authority_protocol import arm
from test_terminal_gazebo_goal import vector


def message(stamp_ns, distance):
    return NS(header=NS(stamp=NS(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)),
              vector=[0.0] * 22, goal_distance_m=distance, depth_sectors=[0.5] * 18,
              linear_velocity_mps=0.1, angular_velocity_radps=0.0)


def test_preflight_does_not_save_a_checkpoint_or_replay():
    messages = []
    node = NS(_runtime_preflight_only=True, _log=lambda *args: messages.append(args))
    Trainer._save_training_state(node)
    assert messages and "preflight" in messages[0][-1]


@pytest.mark.parametrize("outcome", ["GOAL", "COLLISION", "TIMEOUT", "BOUNDARY_3000", "BOUNDARY_23000"])
def test_trainer_stages_live_transitions_until_authority_commits(tmp_path, outcome):
    source = TerminalAuthorityProtocol(producer_id="gazebo-terminal-authority", receiver_id="sim09-trainer")
    now = time.monotonic()
    client = TerminalTrainerClient(arm(), now=now)
    source.start(client.outgoing(now=now)["data"], receipt_monotonic_ns=10)
    source.observe_pose(vector(robot=(0, 0), sec=1), receipt_monotonic_ns=11)
    client.receive(source.start(client.outgoing(now=now)["data"], receipt_monotonic_ns=12), now=now)
    if outcome == "GOAL":
        source.observe_pose(vector(robot=(0.86, 0), sec=2), receipt_monotonic_ns=13)
    replay = OnlineSequenceReplayBuffer(64, seed=1)
    scenario = NS(scenario_id="S001", category="OPEN_GOAL_APPROACH")
    episode = NS(episode_id=8, scenario=scenario, transitions=[])
    commands = []
    updates = []
    collision = {"reason": None}
    boundary = int(outcome.split("_")[1]) if outcome.startswith("BOUNDARY_") else None
    node = NS(
        _episode_active=True, _current_episode=episode,
        _record_handler_observation=lambda *args: None,
        _terminal_client=client, _terminal_quarantine=EpisodeQuarantine(8),
        _terminal_goal_wait_deadline=None, _terminal_goal_max_skew_s=0.2,
        _terminal_pending_outcome=None, _terminal_failed=False,
        _previous_state=None, _previous_action=None, _previous_goal_distance=None,
        _history=deque(maxlen=9), _history_source_stamps_ns=deque(maxlen=9),
        _previous_observation_stamp_ns=None, _current_dynamic_distance=lambda: None,
        _choose_training_action=lambda obs: np.zeros(2, dtype=np.float32),
        _collision_reason_now=lambda: collision["reason"],
        _max_steps=10 if outcome == "TIMEOUT" else 100, _maximum_environment_steps=0,
        _total_environment_steps=0 if boundary is None else boundary - 10,
        _scenario_sampler=NS(obstacle_schedule_enabled=boundary is not None,
            schedule_boundary_after_next_transition=ApprovedPoolSampler.schedule_boundary_after_next_transition),
        _goal_threshold=0.15, _reward_config=RewardConfig(),
        _step_penalty=0.0, _reward_scale=1.0, _depth_near_range=0.15,
        _depth_far_range=6.0, _static_collision_distance=0.15, _static_safe_distance=0.85,
        _static_proximity_max_penalty=0.0, _online_replay=replay,
        _episode_real_return=0.0, _episode_measured_v=[], _episode_measured_abs_w=[],
        _handler_pilot_is_noncollecting=lambda: False,
        _write_trajectory_row=lambda **kwargs: None,
        _append_unified_ledger_row=lambda **kwargs: None,
        _previous_action_control_tick_start_ns=None,
        _log=lambda *args: None,
        _publish_stop=lambda reason: None,
        _send_terminal_command=commands.append,
        _train_after_environment_step=lambda: updates.append(len(replay)),
        _terminal_audit=AppendOnlyLedger(tmp_path / "terminal_handshakes.jsonl"),
        _ledger_run_id="run-a", _episode_id=8,
        _finish_episode=lambda outcome: setattr(node, "finished_outcome", outcome),
        _terminal_fail=lambda reason: (_ for _ in ()).throw(AssertionError(reason)),
    )
    node._admit_confirmed_episode = lambda: Trainer._admit_confirmed_episode(node)
    for step in range(10):
        Trainer._on_observation(node, message(1_000_000_000 + step * 100_000_000, 1.0))
    if outcome == "COLLISION":
        collision["reason"] = "boundary:east"
    Trainer._on_observation(node, message(2_000_000_000, 0.14 if outcome == "GOAL" else 1.0))
    assert len(episode.transitions) == 10 and len(replay) == 0
    if boundary is not None:
        assert node._total_environment_steps == boundary
        assert episode.transitions[-1].outcome == "timeout"
        assert episode.transitions[-1].done is False
    assert updates and all(count == 0 for count in updates)
    assert commands[-1]["kind"] == "candidate" and not node._episode_active
    notice = source.propose(commands[-1]["data"], now=time.monotonic())
    Trainer._on_terminal_authority_event(node, NS(data=json.dumps(notice)))
    assert commands[-1]["kind"] == "receipt" and len(replay) == 0
    confirmation = source.acknowledge(commands[-1]["data"], now=time.monotonic())
    Trainer._on_terminal_authority_event(node, NS(data=json.dumps(confirmation)))
    assert commands[-1]["kind"] == "commit" and len(replay) == 0
    committed = source.commit(commands[-1]["data"])
    Trainer._on_terminal_authority_event(node, NS(data=json.dumps(committed)))
    assert len(replay) == 10 and replay.valid_window_count(9) == 2
    assert node.finished_outcome == {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout",
                                     "BOUNDARY_3000": "timeout", "BOUNDARY_23000": "timeout"}[outcome]
    audit = json.loads((tmp_path / "terminal_handshakes.jsonl").read_text())
    assert audit["status"] == "CONFIRMED" and audit["replay_admitted"] is True


def test_missing_receipt_stops_and_persists_unverified_scene(tmp_path):
    state = np.zeros(22, dtype=np.float32)
    transition = Transition(state, np.zeros(2, dtype=np.float32), 0.0, state, False,
                            "running", 8, "S001", "OPEN_GOAL_APPROACH", 0)
    client = TerminalTrainerClient(arm(), now=time.monotonic())
    episode = NS(scenario=NS(scenario_id="S001"), transitions=[transition])
    node = NS(_terminal_failed=False, _episode_active=True, _reset_pending=False,
              _next_episode_due=0.0, _training_complete=False, _terminal_client=client,
              _current_episode=episode, _ledger_run_id="run-a", _episode_id=8,
              _episode_final_goal_distance=1.0,
              _metrics_dir=tmp_path, _terminal_inspection_saved=False,
              _terminal_audit=AppendOnlyLedger(tmp_path / "terminal_handshakes.jsonl"),
              _log=lambda *args: None)
    Trainer._terminal_fail(node, "receipt timed out")
    assert node._terminal_failed and not node._episode_active
    assert node._next_episode_due == float("inf")
    assert client.state == "FAILED" and node._terminal_inspection_saved
    inspection = next((tmp_path / "unverified_episodes").iterdir())
    data = json.loads((inspection / "inspection.json").read_text())
    assert data["transition_count"] == 1
    assert data["transition_records_are_training_eligible"] is False
    with np.load(inspection / "transitions.npz", allow_pickle=False) as saved:
        assert saved["episode_id"].tolist() == [8]


def test_gazebo_goal_and_trainer_distance_disagreement_stops_episode():
    client = TerminalTrainerClient(arm(), now=time.monotonic())
    client.state = "ACTIVE"
    client.goal_signal = {"source_stamp_ns": 2_000_000_000}
    reasons = []
    node = NS(_episode_active=True, _current_episode=NS(),
              _record_handler_observation=lambda *args: None,
              _previous_observation_stamp_ns=None, _reward_config=RewardConfig(),
              _terminal_client=client, _terminal_goal_wait_deadline=time.monotonic() + 5,
              _terminal_goal_max_skew_s=0.2, _goal_threshold=0.15,
              _collision_reason_now=lambda: None, _terminal_fail=reasons.append)
    Trainer._on_observation(node, message(2_000_000_000, 0.3))
    assert reasons == ["Gazebo goal and trainer goal distance disagree"]


def test_unmatched_goal_observation_waits_without_admitting_or_extending_deadline():
    for stamp, distance in [(2_500_000_000, .1), (1_950_000_000, .16)]:
        client = TerminalTrainerClient(arm(), now=time.monotonic())
        client.state = "ACTIVE"
        client.goal_signal = {"source_stamp_ns": 2_000_000_000}
        reasons = []
        deadline = time.monotonic() + 5
        node = NS(_episode_active=True, _current_episode=NS(),
                  _record_handler_observation=lambda *args: None,
                  _previous_observation_stamp_ns=None, _reward_config=RewardConfig(),
                  _terminal_client=client, _terminal_goal_wait_deadline=deadline,
                  _terminal_goal_max_skew_s=.2, _goal_threshold=.15,
                  _collision_reason_now=lambda: None, _terminal_fail=reasons.append)
        Trainer._on_observation(node, message(stamp, distance))
        assert reasons == []
        assert client.admitted_outcome is None
        assert node._terminal_goal_wait_deadline == deadline


def test_training_reuses_certified_dynamic_motion_and_pose_buffer(monkeypatch):
    from types import SimpleNamespace as NS
    from tld3_episode_manager import TLD3EpisodeManager
    from dynamic_obstacle_evidence import DynamicPoseBuffer

    class Publisher:
        def __init__(self):
            self.messages = []
            self.connected = True
        def valid(self):
            return True
        def has_connections(self):
            return self.connected
        def publish(self, msg):
            self.messages.append((msg.linear.x, msg.linear.y, msg.linear.z))
    pub = Publisher()
    transport = NS(advertise=lambda topic, msgtype: pub)
    box = NS(x=0., y=0., yaw=0., size_x=.5, size_y=.5)
    motion = {'schema_version': 'expert-dynamic-box-motion-1.0',
              'trigger': 'FIRST_ACCEPTED_EXPERT_TICK', 'motion_end': 'EPISODE_END',
              'obstacle_id': 'O01', 'velocity_world_mps': [-.3, 0., 0.]}
    node = object.__new__(Trainer)
    node._gz_transport_node = transport
    node._robot_entity_name = 'qbot2e'
    node._robot_radius = .175
    node._fixed_s8_runtime = NS(dynamic_motion=motion, spec=NS(obstacles=[NS(name='O01', footprint=[box])]))
    Trainer._prepare_training_dynamic(node, 1_000_000_000)
    assert isinstance(node._training_dynamic_pose_buffer, DynamicPoseBuffer)
    assert pub.messages == []
    Trainer._start_training_dynamic(node)
    Trainer._start_training_dynamic(node)
    assert pub.messages == [(-.3, 0., 0.)]
    monkeypatch.setattr(TLD3EpisodeManager, '_publish_stop', lambda self, reason: None)
    Trainer._publish_stop(node, 'terminal')
    assert pub.messages[-1] == (0., 0., 0.)
    assert node._training_dynamic_started is False


def test_training_dynamic_uncertain_start_requires_stop_attempt():
    from types import SimpleNamespace as NS
    class Publisher:
        def has_connections(self): return False
    node = NS(_training_dynamic_motion={'velocity_world_mps': [-.3, 0., 0.]},
              _training_dynamic_started=False, _training_dynamic_publisher=Publisher())
    with pytest.raises(RuntimeError, match='not connected'):
        Trainer._start_training_dynamic(node)
    assert node._training_dynamic_started is True


def test_pose_reset_uses_isolated_gazebo_client_and_checks_reply(monkeypatch):
    from types import SimpleNamespace as NS
    import subprocess
    import threading
    import tld3_episode_manager as manager
    node = NS(_gz_request_lock=threading.Lock())
    calls = []
    def run(args, **kwargs):
        calls.append((args, kwargs))
        return NS(returncode=0, stdout='data: true\n', stderr='')
    monkeypatch.setattr(manager.subprocess, 'run', run)
    request = manager.TLD3EpisodeManager._make_pose_vector([('O01', 1., 2., .25, 0.)])
    manager.TLD3EpisodeManager._request_transport(node, service='/world/lab/set_pose_vector',
        request=request, request_type=manager.GazeboPoseVector, timeout_ms=3000)
    assert calls[0][0][:4] == ['gz', 'service', '-s', '/world/lab/set_pose_vector']
    assert 'O01' in calls[0][0][-1]
    monkeypatch.setattr(manager.subprocess, 'run', lambda *a, **k: NS(returncode=0, stdout='', stderr=''))
    with pytest.raises(RuntimeError, match='service failed'):
        manager.TLD3EpisodeManager._request_transport(node, service='/world/lab/set_pose_vector',
            request=request, request_type=manager.GazeboPoseVector, timeout_ms=3000)
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)
    monkeypatch.setattr(manager.subprocess, 'run', timeout)
    with pytest.raises(TimeoutError, match='service timed out'):
        manager.TLD3EpisodeManager._request_transport(node, service='/world/lab/set_pose_vector',
            request=request, request_type=manager.GazeboPoseVector, timeout_ms=3000)


def test_dynamic_contact_waits_for_pose_then_closes_normally():
    from tld3_episode_manager import TLD3EpisodeManager
    node = object.__new__(Trainer)
    class Buffer:
        obstacle_name = 'O01'
        available = False
        def match(self, stamp):
            return {'source_stamp_ns': stamp} if self.available else None
    buffer = Buffer()
    node._training_dynamic_pose_buffer=buffer
    node._episode_active=True
    node._reset_pending=False
    node._robot_entity_name='qbot2e'
    node._terminal_timeout_s=2.
    node._contact_collision_reason=None
    node._contact_receipt_monotonic_ns=None
    stops=[]
    node._publish_stop=stops.append
    contact=NS(header=NS(stamp=NS(sec=2,nanosec=0)),contacts=[NS(
        collision1=NS(name='qbot2e::base_link::base_collision'),
        collision2=NS(name='O01::geometry::body_collision'))])
    TLD3EpisodeManager._on_contact(node,contact)
    assert stops == ['moving-box contact awaiting synchronized pose']
    assert Trainer._resolve_pending_dynamic_contact(node) is False
    buffer.available=True
    assert Trainer._resolve_pending_dynamic_contact(node) is True
    assert node._pending_dynamic_contact is None
    assert node._contact_collision_reason == 'contact:O01::geometry::body_collision'
    assert stops[-1] == 'physical contact detected'


def test_dynamic_contact_missing_pose_times_out_unverified():
    node = NS(_pending_dynamic_contact=object(), _pending_dynamic_contact_deadline=time.monotonic()-1,
              _terminal_fail=lambda reason: failures.append(reason))
    failures=[]
    assert Trainer._resolve_pending_dynamic_contact(node) is False
    assert failures == ['moving-box contact pose evidence timed out']


def test_run_contract_is_stable_when_schedule_stage_changes(tmp_path):
    from core.td3 import TD3Config
    stage = {'value': 'obstacle-count-1'}
    values = {'approved_pool_transfer_mode': False}
    node = NS(_reward_config=RewardConfig(), _goal_threshold=.15, _robot_radius=.175,
              _world_half_extent=2.5, _static_collision_distance=.15,
              _td3_config=TD3Config(), _training_seed=1, _scenario_seed=2,
              _online_replay_fraction=.6, _frozen_c6_replay=None,
              _scenario_sampler=NS(obstacle_schedule_enabled=True), _metrics_dir=tmp_path,
              _curriculum_stage=lambda: stage['value'],
              get_parameter=lambda name: NS(value=values.get(name, '')))
    Trainer._write_run_manifest(node, False)
    saved = json.loads((tmp_path / 'run_manifest.json').read_text())
    assert saved['curriculum_status'] == 'user-selected-obstacle-count-schedule'
    stage['value'] = 'obstacle-count-1-2'
    Trainer._write_run_manifest(node, True)
    stage['value'] = 'obstacle-count-1-2-3-4'
    Trainer._write_run_manifest(node, True)
