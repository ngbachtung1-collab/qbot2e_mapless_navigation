"""The seed-selected bootstrap scene must not be needlessly replaced."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from core.scenario_manager import ApprovedPoolSampler
from tld3_episode_manager import TLD3EpisodeManager


class InitialPoolSceneNoopTest(unittest.TestCase):
    def test_first_draw_matching_bootstrap_skips_gazebo_mutation(self):
        sampler = ApprovedPoolSampler(
            ROOT / "dataset/scenario_design/results/handoff_approved/approved_coverage_scenario_catalog.jsonl",
            ROOT / "dataset/scenario_design/generated_contact_v2/materialization_index.json",
            seed=20260809,
        )
        sampler.sample_training()
        runtime = sampler.current
        self.assertIsNotNone(runtime)
        node = SimpleNamespace(
            _scenario_sampler=sampler,
            _fixed_s8_runtime=runtime,
            _approved_pool_selection={},
            _log=lambda *args: None,
        )

        # No Gazebo transport members exist on this fixture, so reaching a
        # remove/create request would fail this test.
        TLD3EpisodeManager._install_pool_scene(node)

        self.assertEqual(node._approved_pool_selection["scenario_instance_id"],
                         runtime.scenario_instance_id)
        self.assertEqual(node._approved_pool_selection["draw_index"], 1)
        self.assertEqual(node._approved_pool_selection["partition"], "TRAIN_POOL")


if __name__ == "__main__":
    unittest.main()


def test_pool_pose_verification_waits_for_matching_post_reset_snapshot(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace as NS
    import tld3_episode_manager as module
    from core.scenario_manager import ApprovedPoolSampler
    manifest = tmp_path/'materialization.json'
    manifest.write_text(json.dumps({}))
    class Condition:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def wait(self, timeout):
            node._latest_gazebo_pose_receipt_ns = 102
            node._latest_gazebo_pose_vector = 'fresh'
    observed=[]
    def verify(**kwargs):
        observed.append(kwargs['pose_info_text'])
        if kwargs['pose_info_text'] == 'old':
            raise module.ScenePoseVerificationError('POSE_MISMATCH:qbot2e')
    monkeypatch.setattr(module, 'verify_materialized_pose_info', verify)
    runtime = NS(materialization_manifest_path=str(manifest), spec=NS(initial_yaw=0., goal_x=1., goal_y=1.))
    node = NS(_scenario_sampler=object.__new__(ApprovedPoolSampler), _fixed_s8_runtime=runtime,
        _pose_batch_timeout_ms=1000, _gazebo_pose_condition=Condition(),
        _latest_gazebo_pose_receipt_ns=101, _latest_gazebo_pose_vector='old',
        _spawn_x=0., _spawn_y=0., _reset_odom_tolerance=.2, _reset_yaw_tolerance=.25,
        _approved_pool_selection={}, _log=lambda *args:None)
    module.TLD3EpisodeManager._verify_pool_poses(node, 100)
    assert observed == ['old', 'fresh']
