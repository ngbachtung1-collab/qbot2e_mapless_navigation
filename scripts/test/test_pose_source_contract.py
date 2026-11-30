import pytest

from core.gazebo_interface import resolve_pose_source_lineage


def resolve(**overrides):
    values = dict(saved_source=None, current_source="GAZEBO_WORLD", allow_transfer=False,
                  replay_mode="fresh", checkpoint_sha256="a" * 64, previous_lineage=None)
    values.update(overrides)
    return resolve_pose_source_lineage(**values)


def test_legacy_checkpoint_requires_explicit_transfer_and_fresh_live_replay():
    with pytest.raises(ValueError, match="explicit pose-source transfer"):
        resolve()
    with pytest.raises(ValueError, match="fresh online replay"):
        resolve(allow_transfer=True, replay_mode="restore")
    lineage = resolve(allow_transfer=True)
    assert lineage["saved_pose_source"] == "LEGACY_UNSPECIFIED"
    assert lineage["live_pose_source"] == "GAZEBO_WORLD"
    assert lineage["source_checkpoint_sha256"] == "a" * 64


def test_matching_checkpoint_preserves_prior_transfer_lineage():
    lineage = {"kind": "EXPLICIT_POSE_SOURCE_TRANSFER_V1"}
    assert resolve(saved_source="GAZEBO_WORLD", previous_lineage=lineage) == lineage


def test_evaluation_can_explicitly_label_transfer_without_online_replay():
    result = resolve(allow_transfer=True, replay_mode=None)
    assert result["kind"] == "EXPLICIT_POSE_SOURCE_TRANSFER_V1"
