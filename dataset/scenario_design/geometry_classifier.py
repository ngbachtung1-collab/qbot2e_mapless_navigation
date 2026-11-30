"""Static S-v4 geometry predicates for review; never a Gazebo feasibility claim."""

from __future__ import annotations

from math import atan2, cos, hypot, pi, sin
from typing import Any


FALSE = False
TRUE = True
UNRESOLVED = "UNRESOLVED"


def wrap(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def _segments_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if ((ab_c > 0) != (ab_d > 0)) and ((cd_a > 0) != (cd_b > 0)):
        return True
    return (ab_c == 0 and _on_segment(a, b, c)) or (ab_d == 0 and _on_segment(a, b, d)) or (cd_a == 0 and _on_segment(c, d, a)) or (cd_b == 0 and _on_segment(c, d, b))


def _point_segment_distance(point: tuple[float, float], start: tuple[float, float], end: tuple[float, float]) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    squared_length = dx * dx + dy * dy
    if squared_length == 0:
        return hypot(point[0] - start[0], point[1] - start[1])
    projection = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / squared_length))
    closest = (start[0] + projection * dx, start[1] + projection * dy)
    return hypot(point[0] - closest[0], point[1] - closest[1])


def _segment_distance(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(
        _point_segment_distance(a, c, d),
        _point_segment_distance(b, c, d),
        _point_segment_distance(c, a, b),
        _point_segment_distance(d, a, b),
    )


def box_corners(x: float, y: float, length: float, width: float, yaw: float) -> list[tuple[float, float]]:
    local = ((length / 2, width / 2), (length / 2, -width / 2), (-length / 2, -width / 2), (-length / 2, width / 2))
    return [(x + px * cos(yaw) - py * sin(yaw), y + px * sin(yaw) + py * cos(yaw)) for px, py in local]


def segment_hits_box(start: tuple[float, float], goal: tuple[float, float], box: dict[str, float]) -> bool:
    corners = box_corners(box["x"], box["y"], box["length"], box["width"], box["yaw"])
    def inside(point: tuple[float, float]) -> bool:
        dx, dy = point[0] - box["x"], point[1] - box["y"]
        local_x = dx * cos(box["yaw"]) + dy * sin(box["yaw"])
        local_y = -dx * sin(box["yaw"]) + dy * cos(box["yaw"])
        return abs(local_x) <= box["length"] / 2 and abs(local_y) <= box["width"] / 2

    return inside(start) or inside(goal) or any(
        _segments_intersect(start, goal, corners[i], corners[(i + 1) % 4]) for i in range(4)
    )


def segment_box_distance(start: tuple[float, float], goal: tuple[float, float], box: dict[str, float]) -> float:
    """Return the shortest 2-D distance between a line segment and an oriented box."""
    if segment_hits_box(start, goal, box):
        return 0.0
    corners = box_corners(box["x"], box["y"], box["length"], box["width"], box["yaw"])
    return min(_segment_distance(start, goal, corners[i], corners[(i + 1) % 4]) for i in range(4))


def obstacle_boxes(obstacle: dict[str, Any], inflation_m: float) -> list[dict[str, float]]:
    pose = obstacle["pose"]
    base_yaw = float(pose["yaw_rad"])
    if obstacle["dimensions_m"]:
        length, width, _ = obstacle["dimensions_m"]
        return [{"x": float(pose["x_m"]), "y": float(pose["y_m"]), "length": float(length) + 2 * inflation_m,
                 "width": float(width) + 2 * inflation_m, "yaw": base_yaw}]
    boxes = []
    for component in obstacle["components"]:
        local = component["local_pose"]
        lx, ly = float(local[0]), float(local[1])
        local_yaw = float(component.get("local_yaw_deg", local[5])) * pi / 180.0
        length, width, _ = component["size_xyz"]
        boxes.append({"x": float(pose["x_m"]) + lx * cos(base_yaw) - ly * sin(base_yaw),
                      "y": float(pose["y_m"]) + lx * sin(base_yaw) + ly * cos(base_yaw),
                      "length": float(length) + 2 * inflation_m, "width": float(width) + 2 * inflation_m,
                      "yaw": wrap(base_yaw + local_yaw)})
    return boxes


def _route_predicates(
    record: dict[str, Any], narrow_minimum_m: float, narrow_maximum_m: float
) -> tuple[bool | str, bool | str, dict[str, Any]]:
    """Evaluate route-dependent predicates only from declared, complete evidence."""
    evidence = record.get("route_evidence")
    if not isinstance(evidence, dict) or evidence.get("complete") is not True:
        return UNRESOLVED, UNRESOLVED if len(record["obstacles"]) >= 2 else FALSE, {
            "status": "UNRESOLVED_ROUTE_EVIDENCE"
        }

    object_ids = {obstacle["object_id"] for obstacle in record["obstacles"]}
    valid_boundaries = object_ids | {"WORLD_LEFT", "WORLD_RIGHT", "WORLD_BOTTOM", "WORLD_TOP"}
    narrow_matches: list[str] = []
    corridor_results: list[dict[str, Any]] = []
    for corridor in evidence.get("corridors", []):
        required = ("corridor_id", "route_segment_id", "boundary_obstacle_ids", "minimum_free_width_m", "traversable")
        if any(field not in corridor for field in required):
            return UNRESOLVED, UNRESOLVED, {"status": "INVALID_CORRIDOR_EVIDENCE"}
        boundary_ids = corridor["boundary_obstacle_ids"]
        if (len(boundary_ids) < 2 or len(set(boundary_ids)) != len(boundary_ids)
                or any(identifier not in valid_boundaries for identifier in boundary_ids)
                or all(identifier.startswith("WORLD_") for identifier in boundary_ids)):
            return UNRESOLVED, UNRESOLVED, {"status": "INVALID_CORRIDOR_BOUNDARIES"}
        width = float(corridor["minimum_free_width_m"])
        is_narrow = bool(corridor["traversable"]) and narrow_minimum_m <= width <= narrow_maximum_m
        width_state = "TOO_TIGHT" if width < narrow_minimum_m else "WIDE" if width > narrow_maximum_m else "NARROW_RANGE"
        corridor_results.append({"corridor_id": corridor["corridor_id"], "minimum_free_width_m": width,
                                 "width_state": width_state, "is_narrow": is_narrow})
        if is_narrow:
            narrow_matches.append(corridor["corridor_id"])

    interactions = evidence.get("interactions", [])
    intervals: list[tuple[float, float, str]] = []
    for interaction in interactions:
        if "obstacle_id" not in interaction or "route_interval" not in interaction:
            return UNRESOLVED, UNRESOLVED, {"status": "INVALID_INTERACTION_EVIDENCE"}
        obstacle_id = interaction["obstacle_id"]
        interval = interaction["route_interval"]
        if obstacle_id not in object_ids or len(interval) != 2:
            return UNRESOLVED, UNRESOLVED, {"status": "INVALID_INTERACTION_REFERENCE"}
        begin, end = float(interval[0]), float(interval[1])
        if not 0.0 <= begin < end <= 1.0:
            return UNRESOLVED, UNRESOLVED, {"status": "INVALID_INTERACTION_INTERVAL"}
        intervals.append((begin, end, obstacle_id))

    intervals.sort()
    distinct = len({item[2] for item in intervals}) == len(intervals)
    disjoint = all(left[1] <= right[0] for left, right in zip(intervals, intervals[1:]))
    multi = len(intervals) >= 2 and distinct and disjoint
    return bool(narrow_matches), multi, {
        "status": "COMPLETE",
        "narrow_corridor_ids": narrow_matches,
        "corridor_results": corridor_results,
        "route_interaction_count": len(intervals),
        "route_interactions_distinct_and_disjoint": distinct and disjoint,
    }


def classify_provisional(
    record: dict[str, Any],
    planning_radius_m: float = .175,
    lateral_intrusion_fraction: float = .25,
    narrow_minimum_m: float = .75,
    narrow_maximum_m: float = 1.15,
) -> dict[str, Any]:
    """Apply only predicates decidable from static candidate geometry.

    Narrow-passage connectivity and world/start/goal feasibility intentionally
    remain unresolved until the Gazebo/collision binding gate is satisfied.
    """
    start, goal = record["start"], record["goal"]
    a, b = (float(start["x"]), float(start["y"])), (float(goal["x"]), float(goal["y"]))
    path_dx, path_dy = b[0] - a[0], b[1] - a[1]
    path_length = hypot(path_dx, path_dy)
    if path_length == 0:
        return {"primary_family": "UNKNOWN", "status": "UNRESOLVED", "reason": "ZERO_LENGTH_START_GOAL"}
    if planning_radius_m <= 0 or not 0 < lateral_intrusion_fraction < 1 or not 0 < narrow_minimum_m <= narrow_maximum_m:
        raise ValueError("invalid planning footprint, intrusion fraction, or narrow interval")
    maximum_lateral_intrusion_m = 2 * planning_radius_m * lateral_intrusion_fraction
    frontal = []
    lateral = []
    intrusion_by_object_m: dict[str, float] = {}
    for obstacle in record["obstacles"]:
        # Classification uses the real obstacle outline. Clearance is enforced by
        # the separate feasibility gate and must not change the scenario family.
        raw_distance = min(segment_box_distance(a, b, box) for box in obstacle_boxes(obstacle, 0.0))
        intrusion = max(0.0, planning_radius_m - raw_distance)
        intrusion_by_object_m[obstacle["object_id"]] = intrusion
        if intrusion > maximum_lateral_intrusion_m:
            frontal.append(obstacle["object_id"])
        elif intrusion > 0.0:
            lateral.append(obstacle["object_id"])
    narrow, multi, route_evidence = _route_predicates(record, narrow_minimum_m, narrow_maximum_m)
    predicates = {"P_FRONTAL": bool(frontal), "P_LATERAL": bool(lateral),
                  "P_NARROW": narrow, "P_MULTI": multi}
    true = [name for name, value in predicates.items() if value is True]
    if any(value == "UNRESOLVED" for value in predicates.values()):
        family, status = "UNKNOWN", "UNRESOLVED_CONNECTIVITY_OR_ROUTE_AFFECT"
    elif len(true) == 1:
        family, status = {
            "P_FRONTAL": "FRONTAL_BLOCKAGE",
            "P_LATERAL": "LATERAL_OBSTRUCTION",
            "P_NARROW": "NARROW_PASSAGE",
            "P_MULTI": "MULTI_OBSTACLE_ROUTE",
        }.get(true[0], "UNKNOWN"), "PROVISIONAL"
    elif not true:
        family, status = "OPEN_GOAL_APPROACH", "PROVISIONAL"
    else:
        family, status = "MIXED", "PROVISIONAL"
    return {"primary_family": family, "status": status, "predicate_evidence": predicates,
            "frontal_object_ids": frontal, "lateral_object_ids": lateral,
            "direct_path_intrusion_by_object_m": intrusion_by_object_m,
            "maximum_lateral_intrusion_m": maximum_lateral_intrusion_m,
            "planning_robot_diameter_m": 2 * planning_radius_m,
            "narrow_passage_free_width_m": {"minimum": narrow_minimum_m, "maximum": narrow_maximum_m},
            "route_evidence": route_evidence,
            "classification_scope": "STATIC_CANDIDATE_ONLY"}
