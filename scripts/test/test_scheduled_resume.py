"""Resume checks use real model, replay and mixed-pool artifacts in a temp run."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import run_sim09_training as launcher
from core.scenario_manager import ApprovedPoolSampler
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent
from tld3_training_core import Transition


@pytest.fixture
def scheduled_run(tmp_path):
    import yaml
    settings = yaml.safe_load((launcher.ROOT/'params/qbot2e_sim09_training.yaml').read_text())['qbot_tld3_trainer']['ros__parameters']
    baseline = json.loads((launcher.ROOT/'dataset/dataset_pipeline_unified/reviewed_training_preflight_20261110/final_run_manifest.json').read_text())
    sampler = ApprovedPoolSampler(launcher.REVIEWED_MANIFEST, launcher.REVIEWED_MATERIALIZATIONS,
                                  settings['scenario_seed'], obstacle_schedule_enabled=True)
    sampler.sample_training(environment_steps=0)
    scenario = sampler.current
    frozen = SimpleNamespace(snapshot_id='C6_H9_sim09_threshold_laser_v3:exact_inclusion.jsonl:reward_relabel.jsonl')
    replay = OnlineSequenceReplayBuffer(32, seed=1)
    state = np.zeros(22, dtype=np.float32)
    replay.add(Transition(state=state, action=np.zeros(2, dtype=np.float32), reward=-1.,
        next_state=state, done=False, outcome='running', episode_id=1,
        scenario_id=scenario.source_scenario_id, scenario_category=scenario.spec.category, step_index=0))
    replay.save_npz(tmp_path/'replay.npz')
    extra = {'reward_version': 'sim09_threshold_laser_v3', 'laser_critical_distance_m': .4,
        'laser_safe_distance_m': .8, 'laser_maximum_penalty': 5., 'reward_scale': 1.,
        'replay_mix_contract': 'FIXED_ONLINE_FRACTION_V1', 'online_replay_fraction': .6,
        'observation_pose_source': 'GAZEBO_WORLD', 'frozen_c6_snapshot_id': frozen.snapshot_id,
        'replay_size': 1, 'replay_sha256': launcher.digest(tmp_path/'replay.npz'),
        'approved_pool_sampler_state': sampler.checkpoint_state()}
    agent = TLD3Agent(TD3Config(**baseline['td3_config']), device='cpu', seed=1)
    agent.save_checkpoint(tmp_path/'checkpoint.pt', environment_steps=1, episode_id=1, extra=extra)
    metrics = tmp_path/'metrics'
    metrics.mkdir()
    contract = {**baseline, 'schema_version': 'sim09-training-run-manifest-1.0',
        'curriculum_status': 'user-selected-obstacle-count-schedule',
        'scenario_manifest_sha256': launcher.digest(launcher.REVIEWED_MANIFEST),
        'scenario_materialization_index_sha256': launcher.digest(launcher.REVIEWED_MATERIALIZATIONS),
        'frozen_inclusion_sha256': launcher.digest(launcher.THRESHOLD_LASER_HANDOFF/'exact_inclusion.jsonl'),
        'derived_reward_sha256': launcher.digest(launcher.THRESHOLD_LASER_HANDOFF/'reward_relabel.jsonl'),
        'reward_version': 'sim09_threshold_laser_v3', 'laser_critical_distance_m': .4, 'laser_maximum_penalty': 5., 'online_replay_fraction': .6,
        'obstacle_count_schedule': baseline['obstacle_count_schedule']}
    (metrics/'run_manifest.json').write_text(json.dumps(contract))
    (metrics/'scenario_selections.jsonl').write_text(json.dumps({'episode': 1, 'draw_index': 1,
        'scenario_instance_id': scenario.scenario_instance_id})+'\n')
    return tmp_path, settings, frozen


def test_matching_scheduled_run_is_validated(scheduled_run):
    path, settings, frozen = scheduled_run
    result = launcher.validate_threshold_resume(path, settings, frozen)
    assert result['steps'] == 1 and result['episode'] == 1
    assert len(result['selections']) == 1


def test_changed_replay_is_rejected(scheduled_run):
    path, settings, frozen = scheduled_run
    with (path/'replay.npz').open('ab') as stream:
        stream.write(b'corrupt')
    with pytest.raises(ValueError, match='replay snapshot hashes'):
        launcher.validate_threshold_resume(path, settings, frozen)


def test_conflicting_selection_is_rejected(scheduled_run):
    path, settings, frozen = scheduled_run
    (path/'metrics'/'scenario_selections.jsonl').write_text(json.dumps(
        {'episode': 1, 'draw_index': 1, 'scenario_instance_id': 'wrong'})+'\n')
    with pytest.raises(ValueError, match='episode selection disagree'):
        launcher.validate_threshold_resume(path, settings, frozen)


def test_trainer_save_binds_checkpoint_to_saved_replay(tmp_path):
    from tld3_train_node_sim09 import TLD3Simulation09TrainingNode as Trainer
    from tld3_training_core import RewardConfig
    replay = OnlineSequenceReplayBuffer(32, seed=1)
    captured = {}
    class Agent:
        def save_checkpoint(self, path, **kwargs):
            captured.update(kwargs)
            return Path(path)
    config = RewardConfig()
    node = SimpleNamespace(_runtime_preflight_only=False, _persist_training_state=True,
        _online_replay=replay, _training_replay_path=tmp_path/'replay.npz',
        _checkpoint_path=tmp_path/'checkpoint.pt', _agent=Agent(), _total_environment_steps=0,
        _episode_id=0, _training_seed=1, _scenario_seed=1, _scenario_sampler=None,
        _curriculum_stage=lambda:'test', _step_penalty=0., _reward_scale=1., _reward_config=config,
        _use_gazebo_world_pose=True, _pose_transfer_lineage=None, _static_collision_distance=.15,
        _static_safe_distance=.85, _static_proximity_max_penalty=0., _frozen_c6_replay=None,
        _frozen_c6_update_id=0, _online_replay_fraction=.6, _metrics_dir=tmp_path, _log=lambda *a:None)
    Trainer._save_training_state(node)
    assert captured['extra']['replay_sha256'] == launcher.digest(tmp_path/'replay.npz')
    assert captured['extra']['replay_size'] == 0
    assert not list(tmp_path.glob('.replay-*'))


def test_interrupted_save_recovers_previous_replay(scheduled_run):
    from tld3_train_node_sim09 import TLD3Simulation09TrainingNode as Trainer
    from tld3_training_core import RewardConfig
    path, settings, frozen = scheduled_run
    old_hash = launcher.digest(path/'replay.npz')
    class FailedCheckpoint:
        def save_checkpoint(self, *args, **kwargs):
            raise OSError('simulated interruption before checkpoint replacement')
    node = SimpleNamespace(_runtime_preflight_only=False, _persist_training_state=True,
        _online_replay=OnlineSequenceReplayBuffer(32, seed=1), _training_replay_path=path/'replay.npz',
        _checkpoint_path=path/'checkpoint.pt', _agent=FailedCheckpoint(), _total_environment_steps=2,
        _episode_id=2, _training_seed=1, _scenario_seed=1, _scenario_sampler=None,
        _curriculum_stage=lambda:'test', _step_penalty=0., _reward_scale=1., _reward_config=RewardConfig(),
        _use_gazebo_world_pose=True, _pose_transfer_lineage=None, _static_collision_distance=.15,
        _static_safe_distance=.85, _static_proximity_max_penalty=0., _frozen_c6_replay=None,
        _frozen_c6_update_id=0, _online_replay_fraction=.6, _metrics_dir=path/'metrics', _log=lambda *a:None)
    with pytest.raises(OSError, match='simulated interruption'):
        Trainer._save_training_state(node)
    assert launcher.digest(path/'replay.npz') != old_hash
    assert launcher.digest(path/'replay.npz.previous') == old_hash
    recovered = launcher.validate_threshold_resume(path, settings, frozen)
    assert recovered['replay'] == path/'replay.npz.previous'
    # Do not overwrite the only matching backup with the uncommitted replay.
    with pytest.raises(ValueError, match='mismatch; recover before saving'):
        Trainer._save_training_state(node)
    assert launcher.digest(path/'replay.npz.previous') == old_hash


def test_backup_is_used_if_primary_is_missing(scheduled_run):
    path, settings, frozen = scheduled_run
    (path/'replay.npz').rename(path/'replay.npz.previous')
    assert launcher.validate_threshold_resume(path, settings, frozen)['replay'].name == 'replay.npz.previous'


def test_hard_process_exit_recovers_last_complete_pair(scheduled_run):
    import os
    import subprocess
    import sys
    path, settings, frozen = scheduled_run
    code = r'''
import os, sys
from pathlib import Path
from types import SimpleNamespace as N
from tld3_train_node_sim09 import TLD3Simulation09TrainingNode as Trainer
from core.replay_buffer import OnlineSequenceReplayBuffer
from tld3_training_core import RewardConfig
p=Path(sys.argv[1])
class Agent:
    def save_checkpoint(self,*args,**kwargs): os._exit(73)
n=N(_runtime_preflight_only=False,_persist_training_state=True,
    _online_replay=OnlineSequenceReplayBuffer(32,seed=1),_training_replay_path=p/'replay.npz',
    _checkpoint_path=p/'checkpoint.pt',_agent=Agent(),_total_environment_steps=2,_episode_id=2,
    _training_seed=1,_scenario_seed=1,_scenario_sampler=None,_curriculum_stage=lambda:'test',
    _step_penalty=0.,_reward_scale=1.,_reward_config=RewardConfig(),_use_gazebo_world_pose=True,
    _pose_transfer_lineage=None,_static_collision_distance=.15,_static_safe_distance=.85,
    _static_proximity_max_penalty=0.,_frozen_c6_replay=None,_frozen_c6_update_id=0,
    _online_replay_fraction=.6,_metrics_dir=p/'metrics',_log=lambda *a:None)
Trainer._save_training_state(n)
'''
    child = subprocess.run([sys.executable, '-c', code, str(path)], env=os.environ.copy(),
                           capture_output=True, text=True, timeout=20)
    assert child.returncode == 73, child.stderr
    recovered = launcher.validate_threshold_resume(path, settings, frozen)
    assert recovered['replay'].name == 'replay.npz.previous'
    assert recovered['episode'] == 1 and recovered['steps'] == 1


def test_fresh_launcher_targets_mixed_pool_without_starting_process(tmp_path, monkeypatch):
    import yaml
    from frozen_c6_h9_replay import FrozenC6H9Replay
    config = yaml.safe_load((launcher.ROOT/'params/qbot2e_sim09_training.yaml').read_text())
    args = SimpleNamespace(resume=None, gbl_bank_transfer=False, gbl_pool_transfer=False,
        fresh_laser_replay=False, acknowledge_unverified=False, dry_run=False)
    monkeypatch.setenv('DISPLAY', ':1')
    monkeypatch.setattr(launcher, 'RUNS', tmp_path/'runs')
    monkeypatch.setattr(launcher.torch.cuda, 'get_device_name', lambda index: 'test GPU')
    monkeypatch.setattr(FrozenC6H9Replay, 'from_handoff',
        lambda **kwargs: SimpleNamespace(_entries=[1], h9_exclusions={}))
    command = []
    class Captured(Exception): pass
    def capture(program, argv):
        command.extend(argv)
        raise Captured()
    monkeypatch.setattr(launcher.os, 'execvp', capture)
    with pytest.raises(Captured):
        launcher.prepare_threshold_laser(args, config)
    assert 'gui:=true' in command
    assert 'obstacle_count_schedule_enabled:=true' in command
    assert 'frozen_c6_replay_enabled:=true' in command
    assert 'online_replay_fraction:=0.60' in command
    assert f'approved_pool_manifest:={launcher.REVIEWED_MANIFEST}' in command
    assert f'approved_pool_materialization_index:={launcher.REVIEWED_MATERIALIZATIONS}' in command
