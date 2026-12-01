#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.replay_buffer import EpisodeRecord, EpisodeReplayBuffer, OnlineSequenceReplayBuffer
from core.scenario_manager import ScenarioSpec
from tld3_training_core import Transition

class ReplayDrawIdentityTests(unittest.TestCase):
    def test_legacy_episode_replay_uses_owner_and_keeps_episodes_separate(self):
        import random
        import tld3_training_core as legacy

        self.assertIs(legacy.EpisodeRecord, EpisodeRecord)
        self.assertIs(legacy.EpisodeReplayBuffer, EpisodeReplayBuffer)
        scenario = ScenarioSpec("scene", "open", "train", 1.8, 0, ())
        replay = EpisodeReplayBuffer(10)
        for episode_id in (1, 2):
            episode = EpisodeRecord(episode_id=episode_id, scenario=scenario)
            for step in range(2):
                episode.transitions.append(Transition(np.full(22, episode_id, np.float32),
                    np.zeros(2, np.float32), 0.0, np.full(22, episode_id, np.float32),
                    False, "none", episode_id, "scene", "open", step))
            replay.add_episode(episode)
        batch = replay.sample_contiguous(batch_size=2, history_length=2, rng=random.Random(1))
        for sequence, episode_id in zip(batch["state_sequence"], batch["episode_id"]):
            self.assertTrue(np.all(sequence == episode_id))
        with tempfile.TemporaryDirectory() as tmp:
            with np.load(replay.save_npz(Path(tmp) / "replay.npz"), allow_pickle=False) as data:
                self.assertEqual(data["episode_id"].tolist(), [1, 1, 2, 2])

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
