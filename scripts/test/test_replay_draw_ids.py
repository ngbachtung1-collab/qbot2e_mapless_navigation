#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.replay_buffer import OnlineSequenceReplayBuffer
from tld3_training_core import Transition

class ReplayDrawIdentityTests(unittest.TestCase):
    def test_sample_exposes_stable_final_transition_identity(self):
        replay = OnlineSequenceReplayBuffer(16, seed=1)
        for step in range(3):
            replay.add(Transition(np.zeros(22, np.float32), np.zeros(2, np.float32), 0.0,
                np.zeros(22, np.float32), False, "none", 7, "scene", "open", step))
        batch = replay.sample(2, 2)
        self.assertEqual(batch["draw_final_transition_ids"].tolist(), ["7:1:scene", "7:1:scene"])

    def test_loaded_replay_restores_sampled_transition_identity(self):
        replay = OnlineSequenceReplayBuffer(16, seed=1)
        for step in range(3):
            replay.add(Transition(np.zeros(22, np.float32), np.zeros(2, np.float32), 0.0,
                np.zeros(22, np.float32), False, "none", 7, "scene", "open", step))
        with tempfile.TemporaryDirectory() as tmp:
            path = replay.save_npz(Path(tmp) / "replay.npz")
            restored = OnlineSequenceReplayBuffer(16, seed=1)
            self.assertEqual(restored.load_npz(path), 3)
            self.assertEqual(restored.sample(2, 2)["draw_final_transition_ids"].tolist(),
                             ["7:1:scene", "7:1:scene"])

    def test_window_count_stays_exact_across_episode_boundaries_and_wrap(self):
        replay = OnlineSequenceReplayBuffer(6, seed=1)
        for episode, step in [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1),
                              (2, 2), (2, 3), (3, 0), (3, 1), (3, 2)]:
            # Prime the cache before every write, including the empty buffer.
            replay.valid_window_count(3)
            replay.add(Transition(np.zeros(22, np.float32), np.zeros(2, np.float32), 0.0,
                np.zeros(22, np.float32), False, "none", episode, "scene", "open", step))
            expected = sum(replay._window_physical_indices(end, 3) is not None
                           for end in range(2, len(replay)))
            self.assertEqual(replay.valid_window_count(3), expected)

if __name__ == "__main__":
    unittest.main()
