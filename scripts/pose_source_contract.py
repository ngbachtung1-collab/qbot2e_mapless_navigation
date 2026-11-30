"""Record explicit model transfer when the live pose source changes."""
from __future__ import annotations

from typing import Any

POSE_SOURCES = frozenset({"ODOMETRY", "GAZEBO_WORLD", "LEGACY_UNSPECIFIED"})


def resolve_pose_source_lineage(*, saved_source: Any, current_source: str,
                                allow_transfer: bool, replay_mode: str | None,
                                checkpoint_sha256: str,
                                previous_lineage: Any = None) -> dict[str, Any] | None:
    if current_source not in {"ODOMETRY", "GAZEBO_WORLD"}:
        raise ValueError("invalid live observation pose source")
    source = "LEGACY_UNSPECIFIED" if saved_source is None else saved_source
    if source not in POSE_SOURCES:
        raise ValueError("checkpoint observation pose source is invalid")
    if previous_lineage is not None and not isinstance(previous_lineage, dict):
        raise ValueError("checkpoint pose-source lineage is invalid")
    if source == current_source:
        return previous_lineage
    if not allow_transfer:
        raise ValueError(
            f"checkpoint pose source {source} differs from live source {current_source}; "
            "an explicit pose-source transfer is required")
    if replay_mode == "restore":
        raise ValueError("pose-source transfer requires fresh online replay; historical frozen data stays unchanged")
    if (not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64 or
            any(c not in "0123456789abcdef" for c in checkpoint_sha256)):
        raise ValueError("checkpoint digest is required for pose-source transfer")
    return {"kind": "EXPLICIT_POSE_SOURCE_TRANSFER_V1", "saved_pose_source": source,
            "live_pose_source": current_source, "source_checkpoint_sha256": checkpoint_sha256,
            "previous_lineage": previous_lineage}
