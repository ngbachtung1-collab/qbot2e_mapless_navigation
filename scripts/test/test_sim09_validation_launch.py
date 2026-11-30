from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_eval_launch_is_fixed_s8_and_fail_closed():
    source = (ROOT / "launch/lab_qbot2e_sim09_eval.launch.py").read_text(encoding="utf-8")
    assert "OpaqueFunction(function=_preflight)" in source
    assert '"handler_scenario_purpose": "EVAL"' in source
    assert '"handler_reset_authority_enabled": True' in source
    assert '"fixed_s8_world_path": world_file' in source
    assert '"allow_final_test"' in source
    evaluator_config = (ROOT / "params/qbot2e_sim09_eval.yaml").read_text(encoding="utf-8")
    assert "approved_pool_enabled: false" in evaluator_config
    assert "reward_timeout: 0.0" in evaluator_config
    assert "dynamic_clearance_gain: 0.0" in evaluator_config
    assert "step_penalty: 0.0" in evaluator_config
    assert "static_proximity_max_penalty: 0.0" in evaluator_config


def test_evaluator_records_identity_and_aborted_separately_from_timeout():
    source = (ROOT / "scripts/tld3_eval_node_sim09.py").read_text(encoding="utf-8")
    assert '"scenario_instance_id"' in source
    assert '"source_scenario_id"' in source
    assert '"outcome": "ABORTED"' in source
    assert "evaluation aborted by operational failure" in source
    assert "self._next_episode_due = math.inf" in source
    assert '"schema_version": "SIM09_EVALUATION_PROVENANCE_V1"' in source
    assert '"training_seed": training_seed' in source
    assert '"protocol_sha256"' in source
    assert 'CsvSink(metrics_dir / "evaluation_bound.csv", EVAL_BOUND_FIELDS)' in source


def test_training_checkpoint_records_reproducibility_seeds():
    source = (ROOT / "scripts/tld3_train_node_sim09.py").read_text(encoding="utf-8")
    assert '"training_seed": self._training_seed' in source
    assert '"scenario_seed": self._scenario_seed' in source
