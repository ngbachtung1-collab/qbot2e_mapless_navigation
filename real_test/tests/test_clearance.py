"""Regression tests for edge clearances and the actual emitted SDF geometry."""
import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import yaml

from real_test.tools.generate_scenarios import (
    Rectangle, _rectangle_distance, _point_rectangle_distance,
    _rectangles, generate_scenarios, load_obstacle_library,
)
from real_test.tools.validate_scenarios import (
    ScenarioValidationError, validate_record_clearances, validate_frozen_scenarios,
)

ROOT = Path(__file__).resolve().parents[1]


class ClearanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = yaml.safe_load((ROOT / "scenarios/scenarios.yaml").read_text())
        cls.library = load_obstacle_library()
        spec = importlib.util.spec_from_file_location("spacing_launch", ROOT / "launch/real_test.launch.py")
        cls.launch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.launch)

    def test_analytic_distances(self):
        box = Rectangle(0, 0, 0.5, 0.5, 0)
        self.assertAlmostEqual(_rectangle_distance(box, Rectangle(2, 0, 0.5, 0.5, 0)), 1)
        self.assertAlmostEqual(_rectangle_distance(box, Rectangle(2, 2, 0.5, 0.5, 0)), math.sqrt(2))
        self.assertEqual(_rectangle_distance(box, Rectangle(0, 0, 0.1, 0.1, 0)), 0)
        # Long bars can overlap despite their model origins being far apart.
        self.assertEqual(_rectangle_distance(Rectangle(0, 0, 1, 0.1, 0), Rectangle(1.5, 0, 1, 0.1, 0)), 0)
        rotated = Rectangle(2, 0, 0.5, 0.5, math.pi / 4)
        self.assertAlmostEqual(_rectangle_distance(box, rotated), 1.5 - math.sqrt(0.5))
        self.assertAlmostEqual(_rectangle_distance(rotated, box), _rectangle_distance(box, rotated))

    def test_launch_rejects_overlap_and_insufficient_robot_gap(self):
        for distance in (0, 0.6):
            record = copy.deepcopy(self.document["scenarios"][0])
            record["obstacles"] = [{"obstacle_id": "O01", "library_key": "small_box", "x": distance, "y": 0.0, "yaw": 0.0}]
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaisesRegex(ValueError, "robot gap"):
                    self.launch._write_runtime_files(ROOT / "worlds/baseline.world", record, Path(directory))
                self.assertEqual(list(Path(directory).iterdir()), [])
        record = {"scenario_id": "negative", "start": {"x": 0., "y": 0.}, "goal": {"x": 0., "y": -1.}, "obstacles": [
            {"obstacle_id": "O01", "library_key": "small_box", "x": -0.35, "y": 1.5, "yaw": 0.},
            {"obstacle_id": "O02", "library_key": "small_box", "x": 0.35, "y": 1.5, "yaw": 0.},
        ]}
        with self.assertRaisesRegex(ScenarioValidationError, "obstacle gap"):
            validate_record_clearances(record)

    def test_all_frozen_records_and_repeatability(self):
        self.assertEqual(generate_scenarios(), self.document)
        summary = validate_frozen_scenarios()
        self.assertEqual(summary.route_valid_count, 100)
        for record in self.document["scenarios"]:
            gaps = validate_record_clearances(record)
            self.assertGreater(gaps["start_robot_gap_m"], 0.5)
            self.assertGreater(gaps["goal_robot_gap_m"], 0.5)
            if gaps["obstacle_gap_m"] is not None:
                self.assertGreater(gaps["obstacle_gap_m"], 0.5)

    def test_rendered_worlds_match_validated_geometry(self):
        # Independently compose the model/link/collision frames written to SDF.
        for record in self.document["scenarios"]:
            for instance in ("baseline", "large_1p5"):
                with tempfile.TemporaryDirectory() as directory:
                    world_path, _ = self.launch._write_runtime_files(ROOT / f"worlds/{instance}.world", record, Path(directory))
                    world = ET.parse(world_path).getroot().find("world")
                    robot = world.find("include[name='qbot2e']/pose")
                    self.assertEqual([float(v) for v in robot.text.split()][:2], [record['start']['x'], record['start']['y']])
                    groups = []
                    for i, obstacle in enumerate(record["obstacles"], 1):
                        model = world.find(f"model[@name='obstacle_{i}']")
                        pose = [float(v) for v in model.findtext("pose").split()]
                        c, s = math.cos(pose[5]), math.sin(pose[5])
                        actual = []
                        for link in model.findall("link"):
                            local = [float(v) for v in link.findtext("pose").split()]
                            size = [float(v) for v in link.findtext("collision/geometry/box/size").split()]
                            actual.append(Rectangle(pose[0] + c * local[0] - s * local[1], pose[1] + s * local[0] + c * local[1], size[0]/2, size[1]/2, pose[5] + local[5]))
                        expected = _rectangles(obstacle, self.library)
                        self.assertEqual(len(actual), len(expected))
                        for a, b in zip(actual, expected):
                            for attr in ("x", "y", "half_x", "half_y", "yaw"):
                                self.assertAlmostEqual(getattr(a, attr), getattr(b, attr), places=9)
                            self.assertGreater(_point_rectangle_distance(record['start']['x'], record['start']['y'], a) - 0.175, 0.5)
                        for previous in groups:
                            self.assertGreater(min(_rectangle_distance(a,b) for a in actual for b in previous), 0.5)
                        groups.append(actual)


if __name__ == "__main__":
    unittest.main()
