"""Protect selection from previous runs and reject embedded robot spawns."""

import importlib.util
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
from runtime_isolation import RuntimeIsolation
from core.scenario_manager import (
    BoxFootprint, ObstaclePose, ScenarioSpec, ScenarioSampler, sample_randomized_spawn,
)


def spawn(scenario, jitter=0.0):
    return sample_randomized_spawn(
        scenario=scenario, rng=random.Random(42), position_jitter_m=jitter,
        minimum_offset_m=0.0, sample_attempts=10, robot_radius_m=0.175,
        world_half_extent_m=2.5, obstacle_size_x_m=1.0, obstacle_size_y_m=0.4,
    )


class RuntimeSafetyTests(unittest.TestCase):
    def test_concurrent_launches_get_separate_transports(self):
        leases = [RuntimeIsolation() for _ in range(8)]
        try:
            self.assertEqual(len({lease.domain_id for lease in leases}), 8)
            self.assertEqual(len({lease.partition for lease in leases}), 8)
            for lease in leases:
                self.assertNotEqual(lease.domain_id, 0)
                self.assertEqual(lease.environment()['GZ_PARTITION'], lease.partition)
        finally:
            for lease in leases:
                lease.release()

    def test_bound_udp_domain_is_skipped(self):
        lease = RuntimeIsolation()
        try:
            # Restart allocator at the same domain after release, simulating
            # an orphaned DDS node which still owns its discovery port.
            occupied_domain = lease.domain_id
            lease.release()
            fake_uuid = unittest.mock.Mock(hex=f'{occupied_domain - 101:08x}' + '0' * 24)
            with patch('runtime_isolation.uuid.uuid4', return_value=fake_uuid), patch(
                'runtime_isolation._occupied_udp_ports', return_value={7400 + occupied_domain * 250}
            ):
                other = RuntimeIsolation()
                try:
                    self.assertNotEqual(other.domain_id, occupied_domain)
                finally:
                    other.release()
        finally:
            lease.release()

    def test_fixed_robot_inside_legacy_rotated_and_composite_boxes_rejected(self):
        scenarios = [
            ScenarioSpec('legacy', 'test', 'eval', 1.8, 0, (ObstaclePose('box', 0, 0),)),
            ScenarioSpec('rotated', 'test', 'eval', 1.8, 0, (
                ObstaclePose('box', 0, 0, math.pi/4, (BoxFootprint(0, 0, 0, 1, 1),)),)),
            # The model origin is clear, but a member covers the robot.
            ScenarioSpec('composite', 'test', 'eval', 1.8, 0, (
                ObstaclePose('box', 1, 0, math.pi/2, (BoxFootprint(0, 1, 0, 1, 1),)),)),
            ScenarioSpec('boundary', 'test', 'eval', 1.8, 0, (ObstaclePose('box', -1.5, 1.5),), start_x=2.4),
        ]
        for scenario in scenarios:
            with self.subTest(scenario=scenario.scenario_id):
                self.assertIsNone(spawn(scenario))
        self.assertIsNone(spawn(scenarios[1], jitter=0.01))

    def test_activation_refuses_post_reset_collision(self):
        from core.episode_manager import TLD3EpisodeManager
        manager = TLD3EpisodeManager.__new__(TLD3EpisodeManager)
        manager._current_scenario = ScenarioSpec('bad-reset', 'test', 'eval', 1.8, 0, ())
        manager._latest_observation = object()
        manager._collision_reason_now = lambda: 'obstacle:obstacle_1'
        with self.assertRaisesRegex(ValueError, 'refusing to start'):
            manager._activate_episode()

    def test_all_selected_production_spawns_are_safe(self):
        spec = importlib.util.spec_from_file_location('safety_launch', ROOT/'launch/real_test.launch.py')
        launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launch)
        records = yaml.safe_load((ROOT/'scenarios/scenarios.yaml').read_text())['scenarios']
        for record in records:
            with self.subTest(scenario=record['scenario_id']), tempfile.TemporaryDirectory() as directory:
                _, scenario_file = launch._write_runtime_files(ROOT/'worlds/baseline.world', record, Path(directory))
                cases = ScenarioSampler(scenario_file, seed=0).evaluation_cases()
                self.assertEqual([case.scenario_id for case in cases], [record['scenario_id']])
                actual = spawn(cases[0])
                self.assertIsNotNone(actual)
                self.assertGreater(actual[2], 0.5)
                self.assertEqual(actual[:2], (record['start']['x'], record['start']['y']))


if __name__ == '__main__':
    unittest.main()
