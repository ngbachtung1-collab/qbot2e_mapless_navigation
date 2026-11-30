"""Contract checks for the user-selected environment-transition schedule."""
import hashlib
import json
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from core.scenario_manager import ApprovedPoolSampler, S8RuntimeScenarioError


@pytest.fixture
def catalog(tmp_path: Path):
    rows, entries = [], []
    counts = {}
    for count in (1, 2, 3, 4):
        for variant in range(2):
            sid = f"CAND_{count}_{variant}"
            counts[sid] = count
            rows.append({"scenario_instance_id": sid, "configuration_hash": sid,
                         "primary_family": "UNKNOWN", "partition": "TRAIN_POOL",
                         "reviewer_status": "APPROVED", "approval_state": "APPROVED",
                         "live_feasibility_status": "GAZEBO_CERTIFIED",
                         "obstacles": [{} for _ in range(count)]})
            entries.append({"scenario_instance_id": sid, "configuration_hash": sid,
                            "status": "GAZEBO_CERTIFIED"})
    manifest, index = tmp_path / "manifest.jsonl", tmp_path / "index.json"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    index.write_text(json.dumps({"entries": entries}))
    return manifest, index, counts


def test_exact_boundaries_and_eligible_counts(catalog):
    manifest, index, counts = catalog
    sampler = ApprovedPoolSampler(manifest, index, 17, obstacle_schedule_enabled=True)
    fake = lambda **kw: SimpleNamespace(scenario_instance_id=kw["scenario_instance_id"],
        spec=SimpleNamespace(obstacle_count=counts[kw["scenario_instance_id"]]))
    with patch("core.scenario_manager.load_s8_runtime_scenario", side_effect=fake):
        for step, allowed in ((0, {1}), (2999, {1}), (3000, {1, 2}),
                              (22999, {1, 2}), (23000, {1, 2, 3, 4})):
            found = {sampler.sample_training(environment_steps=step).obstacle_count for _ in range(16)}
            assert found == allowed
    assert sampler.schedule_boundary_after_next_transition(2999)
    assert sampler.schedule_boundary_after_next_transition(22999)
    assert not sampler.schedule_boundary_after_next_transition(3000)
    assert not sampler.schedule_boundary_after_next_transition(23000)


def test_checkpoint_restores_exact_random_sequence_and_rejects_policy_mismatch(catalog):
    manifest, index, counts = catalog
    left = ApprovedPoolSampler(manifest, index, 9, obstacle_schedule_enabled=True)
    right = ApprovedPoolSampler(manifest, index, 9, obstacle_schedule_enabled=True)
    fake = lambda **kw: SimpleNamespace(scenario_instance_id=kw["scenario_instance_id"],
        spec=SimpleNamespace(obstacle_count=counts[kw["scenario_instance_id"]]))
    with patch("core.scenario_manager.load_s8_runtime_scenario", side_effect=fake):
        for _ in range(5): left.sample_training(environment_steps=3000)
        state = json.loads(json.dumps(left.checkpoint_state()))
        checkpoint = io.BytesIO()
        torch.save(state, checkpoint)
        checkpoint.seek(0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        right.restore_checkpoint_state(state)
        for step in (3000, 3000, 22999, 23000, 23000):
            left.sample_training(environment_steps=step)
            right.sample_training(environment_steps=step)
            assert left.current.scenario_instance_id == right.current.scenario_instance_id
        state["schedule_boundaries"] = [1, 2]
        with pytest.raises(S8RuntimeScenarioError): right.restore_checkpoint_state(state)


def test_missing_obstacle_count_fails_closed(catalog):
    manifest, index, _ = catalog
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows if len(row["obstacles"]) != 4))
    with pytest.raises(S8RuntimeScenarioError):
        ApprovedPoolSampler(manifest, index, 1, obstacle_schedule_enabled=True)


def test_scheduled_pool_does_not_boost_frontal_labels(catalog):
    manifest, index, counts = catalog
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    rows[0]["primary_family"] = "FRONTAL_BLOCKAGE"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    sampler = ApprovedPoolSampler(manifest, index, 17, obstacle_schedule_enabled=True)
    fake = lambda **kw: SimpleNamespace(scenario_instance_id=kw["scenario_instance_id"],
        spec=SimpleNamespace(obstacle_count=counts[kw["scenario_instance_id"]]))
    with patch("core.scenario_manager.load_s8_runtime_scenario", side_effect=fake):
        selected = []
        for _ in range(4):
            sampler.sample_training(environment_steps=3000)
            selected.append(sampler.current.scenario_instance_id)
    assert len(set(selected)) == 4


def test_validation_split_is_resolved_from_selected_manifest_and_hash_checked(catalog, tmp_path):
    old_manifest, old_index, _ = catalog
    pool = tmp_path / "scenario_design" / "reviewed_mixed_training_pool_staged"
    pool.mkdir(parents=True)
    manifest, index = pool / "scenario_manifest.jsonl", pool / "materialization_index.json"
    rows = [json.loads(line) for line in old_manifest.read_text().splitlines()]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows if len(row["obstacles"]) != 4))
    index.write_bytes(old_index.read_bytes())
    split = tmp_path / "scenario_design" / "four_obstacle_validation_test" / "split.json"
    split.parent.mkdir()
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    record = {"active": True, "split_manifest_sha256": digest(manifest),
              "split_index_sha256": digest(index)}
    split.write_text(json.dumps(record))
    sampler = ApprovedPoolSampler(manifest, index, 17, obstacle_schedule_enabled=True)
    assert set(sampler._obstacle_counts.values()) == {1, 2, 3}
    record["split_manifest_sha256"] = "changed"
    split.write_text(json.dumps(record))
    with pytest.raises(S8RuntimeScenarioError, match="OBSTACLE_SCHEDULE_REQUIRES"):
        ApprovedPoolSampler(manifest, index, 17, obstacle_schedule_enabled=True)
