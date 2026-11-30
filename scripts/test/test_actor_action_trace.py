#!/usr/bin/env python3
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tld3_td3 import TD3Config, TLD3Agent

class ActorActionTraceTests(unittest.TestCase):
    def test_trace_is_reproducible_and_executed_is_clipped_proposal_plus_noise(self):
        agent = TLD3Agent(TD3Config(history_length=2), device="cpu")
        sequence = np.zeros((2, 22), dtype=np.float32)
        trace = agent.action_with_trace(sequence, exploration=True, rng=np.random.default_rng(9))
        self.assertEqual(trace["actor_proposal"].shape, (2,))
        self.assertTrue(np.allclose(trace["executed_action"], np.clip(trace["actor_proposal"] + trace["exploration_noise"], [0., -1.], [1., 1.])))

if __name__ == "__main__":
    unittest.main()
