from pathlib import Path
import math
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gazebo_scene_pose_verifier import (ScenePoseVerificationError, parse_pose_info,
                                        verify_materialized_pose_info)


def _text(x=1.0):
    return f'''name: "qbot2e"
position {{
 x: 0
 y: 0
}}
orientation {{
 z: 0
 w: 1
}}
name: "goal_marker"
position {{
 x: 1
 y: 2
}}
orientation {{
 z: 0
 w: 1
}}
name: "O01"
position {{
 x: {x}
 y: 0
}}
orientation {{
 z: 0
 w: 1
}}
'''


def _manifest():
    return {"robot_start_pose_world": [0, 0, 0], "goal_world_xy": [1, 2],
            "preserved_interface_signature": {"robot_entity_name": "qbot2e", "goal_entity_name": "goal_marker"},
            "obstacles": [{"object_id": "O01", "model_pose": [1, 0, 0, 0, 0, 0]}]}


def test_verifies_all_scene_entities():
    result = verify_materialized_pose_info(manifest=_manifest(), pose_info_text=_text())
    assert result["verified_entities"] == ["qbot2e", "goal_marker", "O01"]


def test_rejects_obstacle_pose_mismatch():
    with pytest.raises(ScenePoseVerificationError, match="POSE_MISMATCH:O01"):
        verify_materialized_pose_info(manifest=_manifest(), pose_info_text=_text(x=1.1))


def test_robot_settling_tolerance_does_not_relax_static_geometry():
    text = _text().replace("x: 0", "x: 0.00000009", 1)
    with pytest.raises(ScenePoseVerificationError, match="POSE_MISMATCH:qbot2e"):
        verify_materialized_pose_info(manifest=_manifest(), pose_info_text=text)
    verify_materialized_pose_info(manifest=_manifest(), pose_info_text=text, robot_tolerance=0.01)
    with pytest.raises(ScenePoseVerificationError, match="POSE_MISMATCH:O01"):
        verify_materialized_pose_info(manifest=_manifest(), pose_info_text=_text(x=1.0001), robot_tolerance=0.01)


def test_protobuf_omitted_orientation_is_identity():
    poses = parse_pose_info('name: "goal_marker"\nposition {\n x: 1\n}\n')
    assert poses["goal_marker"]["position_x"] == 1.0


def test_protobuf_omitted_zero_w_preserves_pi_yaw():
    poses = parse_pose_info('name: "qbot2e"\norientation {\n z: 1\n}\n')
    assert abs(_yaw_for_test(poses["qbot2e"]) - math.pi) < 1e-12


def _yaw_for_test(pose):
    from gazebo_scene_pose_verifier import _yaw
    return _yaw(pose)
