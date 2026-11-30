"""Check replay composition, real recurrent windows and warm-up fallback."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.replay_buffer import fixed_online_quota, sample_fixed_mix
from frozen_c6_h9_replay import natural_frozen_sampler_config
from core.replay_buffer import OnlineSequenceReplayBuffer
from tld3_training_core import Transition
from core.replay_buffer import SourceAwareReplay


class FrozenFixture:
    def __init__(self):
        self.snapshot_id = "fixture"
        self.sampler_config = natural_frozen_sampler_config(3, 3)
        self.selector = SourceAwareReplay([
            {"transition_id": f"{source}-{i}", "replay_source": source,
             "partition": "TRAIN_POOL", "history_status": "SOURCE_TRUE"}
            for source in ("EXPERT", "FREE_EXPLORE") for i in range(3)
        ], self.snapshot_id)

    def materialize(self, transition_ids):
        n = len(transition_ids)
        return {"state_sequence": np.zeros((n, 9, 22), np.float32),
                "next_state_sequence": np.zeros((n, 9, 22), np.float32),
                "current_state": np.zeros((n, 22), np.float32),
                "action": np.zeros((n, 2), np.float32),
                "reward": np.zeros((n, 1), np.float32),
                "done": np.zeros((n, 1), np.float32)}


def add_steps(replay, count):
    for step in range(count):
        state = np.full(22, step, dtype=np.float32)
        replay.add(Transition(state, np.zeros(2, np.float32), float(step), state + 1,
                              False, "running", 5, "S074", "OPEN_GOAL_APPROACH", step))


class FixedReplayMixTest(unittest.TestCase):
    def sample(self, online, index=1):
        return sample_fixed_mix(frozen=FrozenFixture(), online=online, batch_size=128,
                                history_length=9, online_fraction=.3, update_index=index,
                                seed=17, experiment_id="test")

    def test_integral_quotas_average_exactly_thirty_percent(self):
        counts = [fixed_online_quota(128, .3, i) for i in range(1, 11)]
        self.assertEqual(sum(counts), 384)
        self.assertEqual(set(counts), {38, 39})

    def test_warmup_falls_back_to_saved_data(self):
        online = OnlineSequenceReplayBuffer(128, seed=1)
        add_steps(online, 8)
        result = self.sample(online)
        self.assertEqual((result.online_count, result.frozen_count), (0, 128))
        self.assertEqual(result.batch["state_sequence"].shape, (128, 9, 22))

    def test_live_draws_are_real_contiguous_h9_windows(self):
        online = OnlineSequenceReplayBuffer(128, seed=1)
        add_steps(online, 60)
        result = self.sample(online)
        self.assertEqual((result.online_count, result.frozen_count), (38, 90))
        self.assertEqual(len(result.draws), 128)
        self.assertEqual(sum(d["replay_source"] == "ONLINE_TRAINING" for d in result.draws), 38)
        for sequence in result.batch["state_sequence"][-38:]:
            np.testing.assert_array_equal(np.diff(sequence[:, 0]), np.ones(8))


if __name__ == "__main__":
    unittest.main()
