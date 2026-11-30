import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.scenario_manager import ApprovedPoolSampler


class FrontalBoostTest(unittest.TestCase):
    def test_training_pass_gives_frontal_cases_one_quarter(self):
        sampler = object.__new__(ApprovedPoolSampler)
        sampler._other_ids = tuple(f"open-{i}" for i in range(66))
        sampler._blockage_ids = tuple(f"block-{i}" for i in range(16))
        sampler.ids = sampler._other_ids + sampler._blockage_ids
        values = sampler._new_pass(random.Random(42), None)
        self.assertEqual(len(values), 88)
        self.assertEqual(sum(value in sampler._blockage_ids for value in values), 22)
        self.assertTrue(set(sampler.ids).issubset(values))
        self.assertEqual(values, sampler._new_pass(random.Random(42), None))

    def test_single_family_keeps_one_slot_per_scene(self):
        sampler = object.__new__(ApprovedPoolSampler)
        sampler.ids = ("a", "b", "c")
        sampler._blockage_ids = ()
        sampler._other_ids = sampler.ids
        values = sampler._new_pass(random.Random(2), "a")
        self.assertEqual(set(values), set(sampler.ids))
        self.assertNotEqual(values[-1], "a")


if __name__ == "__main__":
    unittest.main()
