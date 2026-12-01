from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from tld3_training_core import contact_collision_reason, contact_matches_collision_geometry


BASE = "qbot2e::base_link::base_collision"


def test_legacy_geometry_exports_use_canonical_owners():
    import tld3_training_core as legacy
    from core import gazebo_interface, scenario_manager

    for name in ("circle_intersects_oriented_box", "contact_collision_reason",
                 "contact_matches_collision_geometry"):
        assert getattr(legacy, name) is getattr(gazebo_interface, name)
    assert legacy.nearest_dynamic_distance is scenario_manager.nearest_dynamic_distance


def test_contact_reason_accepts_either_pair_order_and_is_deterministic():
    pairs = [
        ("O01::geometry::component_2_collision", BASE),
        (BASE, "O01::geometry::component_1_collision"),
    ]
    assert contact_collision_reason(pairs, robot_base_collision=BASE) == (
        "contact:O01::geometry::component_1_collision,"
        "O01::geometry::component_2_collision"
    )


def test_unrelated_contacts_do_not_terminate_robot_episode():
    pairs = [("ground::collision", "O01::geometry::component_1_collision")]
    assert contact_collision_reason(pairs, robot_base_collision=BASE) is None


def test_stale_contact_is_rejected_when_current_scene_geometry_is_clear():
    assert not contact_matches_collision_geometry(
        "contact:O03::geometry::body_collision", None)
    assert not contact_matches_collision_geometry(
        "contact:O03::geometry::body_collision", "obstacle:O01")
    assert contact_matches_collision_geometry(
        "contact:O03::geometry::body_collision", "obstacle:O03")


def test_sim09_subscribes_latches_stops_and_clears_contact_evidence():
    source = (ROOT / "core/episode_manager.py").read_text(encoding="utf-8")
    assert 'self.declare_parameter("contact_topic", "/qbot2e/contacts")' in source
    assert "self._on_contact_guarded" in source
    assert 'self._publish_stop("physical contact detected")' in source
    collision = source[source.index("def _collision_reason_now"):source.index("def _collision_now")]
    assert "_collision_geometry_reason_now" in collision
    assert "contact_matches_collision_geometry" in source
    reset = source[source.index("def _begin_episode_reset"):source.index("def _begin_handler_episode_reset")]
    assert "self._contact_collision_reason = None" in reset


def test_moving_contact_uses_timestamped_pose_not_obstacle_start_geometry():
    from types import SimpleNamespace as NS
    import pytest
    from core.episode_manager import TLD3EpisodeManager

    class Buffer:
        obstacle_name = 'O01'
        def __init__(self):
            self.available = True
        def match(self, stamp):
            return {'source_stamp_ns': stamp} if self.available else None

    buffer = Buffer()
    stopped = []
    node = NS(_episode_active=True, _reset_pending=False, _robot_entity_name='qbot2e',
              _training_dynamic_pose_buffer=buffer, _terminal_timeout_s=1., _contact_collision_reason=None,
              _contact_receipt_monotonic_ns=None, _publish_stop=stopped.append,
              _collision_geometry_reason_now=lambda: None)
    msg = NS(header=NS(stamp=NS(sec=1, nanosec=100)), contacts=[NS(
        collision1=NS(name=BASE), collision2=NS(name='O01::geometry::body_collision'))])
    TLD3EpisodeManager._on_contact(node, msg)
    assert node._contact_collision_reason == 'contact:O01::geometry::body_collision'
    assert stopped == ['physical contact detected']
    node._contact_collision_reason = None
    buffer.available = False
    TLD3EpisodeManager._on_contact(node, msg)
    assert node._contact_collision_reason is None
    assert node._pending_dynamic_contact is msg
    assert stopped[-1] == 'moving-box contact awaiting synchronized pose'
