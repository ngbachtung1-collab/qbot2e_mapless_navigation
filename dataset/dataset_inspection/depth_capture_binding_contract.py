"""Static D2/D8 source-binding gate for future raw-depth capture.

It checks a declaration; it never subscribes to a camera, reads a frame, or
writes an image artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DepthBindingViolation:
    code: str
    detail: str


REQUIRED_FIELDS = {
    "source_status", "raw_depth_frame_id", "run_id", "camera_timestamp_ns",
    "clock_domain", "encoding", "actor_history_reference", "max_alignment_delta_ns",
    "completed_training_episode_counter", "collection_phase", "checkpoint_reference",
    "histogram_bin_count", "grayscale_scale_mode",
}
SUPPORTED_ENCODINGS = {"32FC1", "16UC1", "MONO16"}


def validate_depth_capture_binding(binding: dict[str, Any]) -> list[DepthBindingViolation]:
    """Require the packet's source identity, alignment, and presentation facts."""
    violations: list[DepthBindingViolation] = []
    for field in sorted(REQUIRED_FIELDS - binding.keys()):
        violations.append(DepthBindingViolation("MISSING_BINDING_FIELD", field))
    if violations:
        return violations
    if binding["source_status"] != "VERIFIED":
        violations.append(DepthBindingViolation("UNVERIFIED_DEPTH_SOURCE", str(binding["source_status"])))
    for field in ("raw_depth_frame_id", "run_id", "clock_domain", "actor_history_reference", "collection_phase", "checkpoint_reference"):
        if not isinstance(binding[field], str) or not binding[field].strip():
            violations.append(DepthBindingViolation("UNBOUND_PROVENANCE_FIELD", field))
    if not isinstance(binding["camera_timestamp_ns"], int) or binding["camera_timestamp_ns"] < 0:
        violations.append(DepthBindingViolation("UNBOUND_CAMERA_TIMESTAMP", "camera_timestamp_ns"))
    if not isinstance(binding["max_alignment_delta_ns"], int) or binding["max_alignment_delta_ns"] < 0:
        violations.append(DepthBindingViolation("UNVERIFIED_ALIGNMENT_TOLERANCE", "max_alignment_delta_ns"))
    if not isinstance(binding["completed_training_episode_counter"], int) or binding["completed_training_episode_counter"] < 0:
        violations.append(DepthBindingViolation("UNBOUND_EPISODE_COUNTER", "completed_training_episode_counter"))
    if binding["encoding"] not in SUPPORTED_ENCODINGS:
        violations.append(DepthBindingViolation("UNBOUND_DEPTH_ENCODING", str(binding["encoding"])))
    if binding["histogram_bin_count"] != 40:
        violations.append(DepthBindingViolation("RAW_DEPTH_BIN_COUNT_MISMATCH", str(binding["histogram_bin_count"])))
    if binding["grayscale_scale_mode"] != "FIXED":
        violations.append(DepthBindingViolation("GRAYSCALE_SCALE_NOT_FIXED", str(binding["grayscale_scale_mode"])))
    return violations


def depth_capture_status(binding: dict[str, Any]) -> dict[str, Any]:
    """Return gate status without asserting that a raw frame exists."""
    violations = validate_depth_capture_binding(binding)
    return {
        "status": "DEPTH_CAPTURE_BINDING_READY" if not violations else "DEPTH_CAPTURE_BINDING_BLOCKED",
        "violations": [item.code for item in violations],
        "frame_captured": False,
        "frame_rendered": False,
    }
