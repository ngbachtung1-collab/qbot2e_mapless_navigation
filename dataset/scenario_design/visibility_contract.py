"""Privileged scenario-visibility accounting, separate from mapless actor inputs."""

from __future__ import annotations

from math import atan2
from typing import Any


def frustum_eligibility(camera_point: dict[str, float], horizontal_half_fov_rad: float | None,
                        vertical_half_fov_rad: float | None, near_m: float | None, far_m: float | None) -> dict[str, Any]:
    """Evaluate a point in a *pre-bound canonical camera frame* (forward/lateral/vertical)."""
    if None in (horizontal_half_fov_rad, vertical_half_fov_rad, near_m, far_m):
        return {"status": "VISIBILITY_UNRESOLVED_TRANSFORM", "is_in_fov": None}
    forward, lateral, vertical = (float(camera_point[key]) for key in ("forward_m", "lateral_m", "vertical_m"))
    if forward < near_m or forward > far_m:
        return {"status": "NOT_IN_FOV", "is_in_fov": False, "reason": "CLIP_RANGE"}
    if abs(atan2(lateral, forward)) > float(horizontal_half_fov_rad) or abs(atan2(vertical, forward)) > float(vertical_half_fov_rad):
        return {"status": "NOT_IN_FOV", "is_in_fov": False, "reason": "FRUSTUM_ANGLE"}
    return {"status": "FRUSTUM_ELIGIBLE", "is_in_fov": True}


def visibility_counts(valid_pixels: int | None, projected_pixels: int | None, geometric_first_hits: int | None,
                      depth_confirmed_hits: int | None) -> dict[str, Any]:
    """Keep geometric visibility, depth confirmation and invalidity distinct."""
    if None in (valid_pixels, projected_pixels, geometric_first_hits):
        return {"status": "NOT_OBSERVABLE", "reason": "MISSING_GEOMETRY_OR_FRAME_ACCOUNTING"}
    if min(valid_pixels, projected_pixels, geometric_first_hits) < 0 or geometric_first_hits > projected_pixels:
        raise ValueError("invalid visibility counts")
    result: dict[str, Any] = {
        "status": "GEOMETRIC_ONLY" if depth_confirmed_hits is None else "DEPTH_ALIGNED",
        "n_valid": valid_pixels, "n_projected": projected_pixels, "n_first_geom_hit": geometric_first_hits,
        "geometric_occluded_count": projected_pixels - geometric_first_hits,
        "geometric_visible": geometric_first_hits > 0,
        "visible_fraction_of_projected": geometric_first_hits / projected_pixels if projected_pixels else None,
        "pixel_fraction": None, "depth_confirmed": None,
    }
    if depth_confirmed_hits is not None:
        if depth_confirmed_hits < 0 or depth_confirmed_hits > geometric_first_hits:
            raise ValueError("invalid depth-confirmed count")
        result["n_first_hit"] = depth_confirmed_hits
        result["pixel_fraction"] = depth_confirmed_hits / valid_pixels if valid_pixels else None
        result["depth_confirmed"] = depth_confirmed_hits > 0
    return result


def actor_visibility_boundary() -> dict[str, str]:
    return {"visibility_metadata": "PRIVILEGED_INSPECTION_ONLY", "actor_input": "FORBIDDEN_WITHOUT_OBSERVATION_REDESIGN"}
