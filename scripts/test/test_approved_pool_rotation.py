from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from core.scenario_manager import ApprovedPoolSampler, S8RuntimeScenarioError, pool_environment_signature


def sampler():
    return ApprovedPoolSampler(
        ROOT / "dataset/scenario_design/results/handoff_approved/scenario_manifest.jsonl",
        ROOT / "dataset/scenario_design/generated_contact_v2/materialization_index.json", 20260809)


def test_full_pass_exactly_covers_training_pool_and_never_repeats_at_boundary():
    source = sampler()
    seen = []
    signatures = set()
    for _ in range(67):
        source.sample_training()
        seen.append(source.current.scenario_instance_id)
        signatures.add(pool_environment_signature(source.current))
    assert len(source.ids) == 66
    assert set(seen[:66]) == set(source.ids)
    assert len(set(seen[:66])) == 66
    assert seen[65] != seen[66]
    assert len(signatures) == 1


def test_seed_reproduces_sequence_and_world_geometry_changes():
    a, b = sampler(), sampler()
    geometries = []
    for _ in range(5):
        x, y = a.sample_training(), b.sample_training()
        assert a.current.scenario_instance_id == b.current.scenario_instance_id
        assert x == y
        geometries.append(x.obstacles)
    assert geometries[0] != geometries[1]


def test_unapproved_difficulty_never_silently_filters_or_promotes():
    source = sampler()
    with pytest.raises(S8RuntimeScenarioError, match="NO_VALIDATED_DIFFICULTY"):
        source.sample_training(max_curriculum_level=0)
    assert source.draw_index == 0


@pytest.mark.parametrize("draws_before_checkpoint", [0, 2, 65, 66, 67])
def test_resume_preserves_rotation_across_pass_boundaries(draws_before_checkpoint):
    original = sampler()
    for _ in range(draws_before_checkpoint):
        original.sample_training()
    saved = original.checkpoint_state()
    restored = sampler()
    restored.restore_checkpoint_state(saved)
    for _ in range(5):
        original.sample_training()
        restored.sample_training()
        assert restored.current.scenario_instance_id == original.current.scenario_instance_id
        assert restored.draw_index == original.draw_index


def test_legacy_selection_recovers_the_next_draw_and_rejects_changed_assets():
    original = sampler()
    for _ in range(2):
        original.sample_training()
    current = original.current
    selection = {
        "partition": "TRAIN_POOL", "selection_seed": original.seed,
        "catalog_hash": current.catalog_sha256, "draw_index": original.draw_index,
        "scenario_instance_id": current.scenario_instance_id,
        "configuration_hash": current.configuration_hash, "world_sha256": current.world_sha256,
    }
    restored = sampler()
    restored.restore_recorded_selection(selection)
    original.sample_training()
    restored.sample_training()
    assert restored.current.scenario_instance_id == original.current.scenario_instance_id
    with pytest.raises(S8RuntimeScenarioError, match="ASSET_MISMATCH"):
        sampler().restore_recorded_selection({**selection, "world_sha256": "wrong"})


def test_sampler_checkpoint_rejects_identity_or_catalog_changes():
    source = sampler()
    source.sample_training()
    state = source.checkpoint_state()
    with pytest.raises(S8RuntimeScenarioError, match="IDENTITY_MISMATCH"):
        sampler().restore_checkpoint_state({**state, "current_scenario_instance_id": "wrong"})
    with pytest.raises(S8RuntimeScenarioError, match="ASSETS_OR_SEED_MISMATCH"):
        sampler().restore_checkpoint_state({**state, "catalog_hash": "wrong"})


def test_native_pytorch_checkpoint_round_trip_preserves_pool_state(tmp_path):
    import torch
    from core.td3 import TLD3Agent, TD3Config

    source = sampler()
    for _ in range(3):
        source.sample_training()
    checkpoint = tmp_path / "resume.pt"
    agent = TLD3Agent(TD3Config(history_length=9), device="cpu", seed=9)
    agent.save_checkpoint(checkpoint, environment_steps=10, episode_id=3,
                          extra={"approved_pool_sampler_state": source.checkpoint_state()})
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = sampler()
    restored.restore_checkpoint_state(saved["extra"]["approved_pool_sampler_state"])
    source.sample_training()
    restored.sample_training()
    assert restored.current.scenario_instance_id == source.current.scenario_instance_id
