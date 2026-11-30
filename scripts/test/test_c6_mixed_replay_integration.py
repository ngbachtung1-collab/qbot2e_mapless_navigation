"""One real-bank CPU update proves the selected sources reach native TLD3."""
from pathlib import Path
import csv
import json
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fixed_replay_mix import sample_fixed_mix
from frozen_c6_h9_replay import FrozenC6H9Replay
from s8_runtime_scenario import ApprovedPoolSampler
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.td3 import TD3Config, TLD3Agent
from tld3_training_core import Transition
from tld3_metrics import CsvSink
from unified_ledger import AppendOnlyLedger
from tld3_train_node_sim09 import TLD3Simulation09TrainingNode


class MixedReplayIntegrationTest(unittest.TestCase):
    def test_real_frozen_bank_and_live_h9_reach_one_native_optimizer_update(self):
        frozen = FrozenC6H9Replay.from_handoff(
            project_root=ROOT,
            exact_inclusion_path=ROOT / "dataset/collection_handoff/unified_frozen_bank_8966/exact_inclusion.jsonl",
            derived_reward_path=ROOT / "dataset/reward_relabeling/c6_simple_static_v1/reward_relabel.jsonl",
        )
        self.assertEqual(len(frozen._entries), 8878)
        sampler = ApprovedPoolSampler(
            ROOT / "dataset/scenario_design/results/handoff_approved/approved_coverage_scenario_catalog.jsonl",
            ROOT / "dataset/scenario_design/generated_contact_v2/materialization_index.json",
            seed=9,
        )
        spec = sampler.sample_training()
        runtime = sampler.current
        assert runtime is not None
        online = OnlineSequenceReplayBuffer(128, seed=7)
        for step in range(72):
            state = np.full(22, step / 100.0, np.float32)
            online.add(Transition(state, np.asarray([.2, .1], np.float32), .1,
                                  state + .01, False, "running", 1, spec.scenario_id,
                                  spec.category, step))
        sampler.manager.record(runtime.scenario_instance_id)
        selection = {
            "scenario_instance_id": runtime.scenario_instance_id,
            "configuration_hash": runtime.configuration_hash,
            "catalog_hash": runtime.catalog_sha256,
            "partition": "TRAIN_POOL",
            "family": spec.category,
            "source_scenario_id": spec.scenario_id,
        }
        config = TD3Config(history_length=9, batch_size=128, warmup_transitions=128)
        torch.set_num_threads(2)
        agent = TLD3Agent(config, device="cpu", seed=9)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            node = SimpleNamespace(
                _td3_config=config,
                _frozen_c6_manager=object(),
                _training_started=False,
                _frozen_c6_replay=frozen,
                _online_replay=online,
                _online_replay_fraction=.5,
                _frozen_c6_update_id=0,
                _training_seed=9,
                _ledger_run_id="offline-verification",
                _agent=agent,
                _total_environment_steps=72,
                _scenario_sampler=sampler,
                _episode_selections={1: selection},
                _mixed_draw_ledger=AppendOnlyLedger(output / "optimizer_draws.jsonl"),
                _source_mix_sink=CsvSink(output / "source_mix.csv", (
                    "critic_update", "batch_size", "expert_draws", "free_explore_draws",
                    "online_training_draws", "target_online_draws", "online_eligible_windows",
                    "warmup_fallback")),
                _log=lambda *args: None,
                _record_td3_update=lambda metrics, **kwargs: setattr(node, "recorded_update", (metrics, kwargs)),
            )
            node._validate_mixed_draws = lambda draws: TLD3Simulation09TrainingNode._validate_mixed_draws(node, draws)
            TLD3Simulation09TrainingNode._train_after_environment_step(node)
            node._source_mix_sink.close()

            metrics, record_args = node.recorded_update
            self.assertEqual(metrics.critic_update, 1)
            self.assertEqual(record_args["draw_source"], "MIXED_C6_ONLINE")
            self.assertTrue(np.isfinite(metrics.critic1_loss))
            ledger = json.loads((output / "optimizer_draws.jsonl").read_text().splitlines()[0])
            self.assertEqual(len(ledger["draw_final_transition_ids"]), 128)
            self.assertEqual(ledger["draw_sources"].count("ONLINE_TRAINING"), 64)
            self.assertEqual(ledger["draw_sources"].count("EXPERT") +
                             ledger["draw_sources"].count("FREE_EXPLORE"), 64)
            self.assertTrue(all(sid == runtime.scenario_instance_id
                                for sid, source in zip(ledger["draw_scenario_instance_ids"],
                                                       ledger["draw_sources"])
                                if source == "ONLINE_TRAINING"))
            with (output / "source_mix.csv").open(newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["online_training_draws"], "64")
            self.assertEqual(row["target_online_draws"], "64")
            self.assertEqual(row["online_eligible_windows"], "64")
            self.assertEqual(row["warmup_fallback"], "False")

            # Provenance conflicts must fail before a later update can consume
            # a batch under a changed episode/partition identity.
            bad_selection = dict(selection, partition="WITHIN_FAMILY_HOLDOUT")
            node._episode_selections = {1: bad_selection}
            with self.assertRaisesRegex(ValueError, "provenance disagrees"):
                TLD3Simulation09TrainingNode._validate_mixed_draws(
                    node, ({"replay_source": "ONLINE_TRAINING", "episode_id": 1,
                            "scenario_source_id": spec.scenario_id},))


if __name__ == "__main__":
    unittest.main()
