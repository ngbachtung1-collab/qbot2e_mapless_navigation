from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from expert_episode_contract import ExpertEpisodeContract

def event(seq, kind, episode, epoch):
    return {"event_seq": seq, "event": kind, "run_id": "run", "episode_id": episode,
            "source_epoch_id": epoch, "scenario_instance_id": f"CAND_{episode}",
            "scenario_source_id": f"S{episode:03d}", "scenario_family_id": "OPEN_GOAL_APPROACH",
            "configuration_hash": "a" * 64}

class ExpertEpisodeContractTests(unittest.TestCase):
    def test_distinct_epoch_allows_next_episode_after_clock_rewind(self):
        contract = ExpertEpisodeContract()
        contract.apply(event(1, "EPISODE_START", 1, "episode-1"), pending_action=False)
        contract.apply(event(2, "EPISODE_END", 1, "episode-1"), pending_action=False)
        active = contract.apply(event(3, "EPISODE_START", 2, "episode-2"), pending_action=False)
        self.assertEqual(active.episode_id, 2)

    def test_epoch_reuse_and_pending_boundary_fail_closed(self):
        contract = ExpertEpisodeContract()
        contract.apply(event(1, "EPISODE_START", 1, "same"), pending_action=False)
        with self.assertRaisesRegex(ValueError, "pending"):
            contract.apply(event(2, "EPISODE_END", 1, "same"), pending_action=True)
        contract.apply(event(2, "EPISODE_END", 1, "same"), pending_action=False)
        with self.assertRaisesRegex(ValueError, "reused"):
            contract.apply(event(3, "EPISODE_START", 2, "same"), pending_action=False)

if __name__ == "__main__": unittest.main()
