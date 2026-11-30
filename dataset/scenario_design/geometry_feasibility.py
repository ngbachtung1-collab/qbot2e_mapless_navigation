"""Conservative static preflight for candidate scenarios, not Gazebo certification."""

from __future__ import annotations

from collections import deque
from typing import Any

from geometry_classifier import box_corners, obstacle_boxes


def _axes(corners: list[tuple[float, float]]) -> list[tuple[float, float]]:
    axes = []
    for index, point in enumerate(corners):
        nxt = corners[(index + 1) % len(corners)]
        dx, dy = nxt[0] - point[0], nxt[1] - point[1]
        axes.append((-dy, dx))
    return axes


def _interval(points: list[tuple[float, float]], axis: tuple[float, float]) -> tuple[float, float]:
    values = [point[0] * axis[0] + point[1] * axis[1] for point in points]
    return min(values), max(values)


def boxes_overlap(left: dict[str, float], right: dict[str, float]) -> bool:
    left_corners = box_corners(left["x"], left["y"], left["length"], left["width"], left["yaw"])
    right_corners = box_corners(right["x"], right["y"], right["length"], right["width"], right["yaw"])
    for axis in _axes(left_corners) + _axes(right_corners):
        a, b = _interval(left_corners, axis), _interval(right_corners, axis)
        if a[1] < b[0] or b[1] < a[0]:
            return False
    return True


def point_in_box(point: tuple[float, float], box: dict[str, float]) -> bool:
    # A degenerate zero-size box at the point shares the same SAT predicate.
    probe = {"x": point[0], "y": point[1], "length": 0.0, "width": 0.0, "yaw": 0.0}
    return boxes_overlap(probe, box)


def static_preflight(
    record: dict[str, Any],
    world_half_extent_m: float,
    robot_radius_m: float,
    minimum_navigation_clearance_m: float = .20,
) -> dict[str, Any]:
    if world_half_extent_m <= 0 or robot_radius_m < 0 or minimum_navigation_clearance_m < 0:
        raise ValueError("invalid world, robot radius, or navigation clearance")
    raw_by_object = {obstacle["object_id"]: obstacle_boxes(obstacle, 0.0) for obstacle in record["obstacles"]}
    required_center_clearance_m = robot_radius_m + minimum_navigation_clearance_m
    inflated_by_object = {
        obstacle["object_id"]: obstacle_boxes(obstacle, required_center_clearance_m)
        for obstacle in record["obstacles"]
    }
    issues: list[dict[str, str]] = []
    for object_id, boxes in raw_by_object.items():
        for box in boxes:
            if any(abs(value) > world_half_extent_m for point in box_corners(box["x"], box["y"], box["length"], box["width"], box["yaw"]) for value in point):
                issues.append({"kind": "WORLD_BOUNDARY", "object_id": object_id})
                break
    for name in ("start", "goal"):
        point = (float(record[name]["x"]), float(record[name]["y"]))
        for object_id, boxes in inflated_by_object.items():
            if any(point_in_box(point, box) for box in boxes):
                issues.append({"kind": f"{name.upper()}_FOOTPRINT_COLLISION", "object_id": object_id})
    object_ids = sorted(raw_by_object)
    for index, left_id in enumerate(object_ids):
        for right_id in object_ids[index + 1:]:
            if any(boxes_overlap(left, right) for left in raw_by_object[left_id] for right in raw_by_object[right_id]):
                issues.append({"kind": "DISTINCT_OBSTACLE_OVERLAP", "object_id": f"{left_id},{right_id}"})
    return {"status": "STATIC_PREFLIGHT_PASS" if not issues else "STATIC_PREFLIGHT_FAIL", "issues": issues,
            "world_half_extent_m": world_half_extent_m, "robot_radius_m": robot_radius_m,
            "minimum_navigation_clearance_m": minimum_navigation_clearance_m,
            "required_obstacle_center_clearance_m": required_center_clearance_m,
            "not_certified": ["Gazebo spawn/reset", "collision-engine agreement", "route connectivity", "controller feasibility"]}


def geometric_path_check(
    record: dict[str, Any],
    world_half_extent_m: float,
    robot_radius_m: float,
    resolution_m: float,
    minimum_navigation_clearance_m: float = .20,
) -> dict[str, Any]:
    """Conservative 4-connected configuration-space search at one resolution."""
    if resolution_m <= 0:
        raise ValueError("resolution must be positive")
    preflight = static_preflight(record, world_half_extent_m, robot_radius_m, minimum_navigation_clearance_m)
    collision_issues = {"START_FOOTPRINT_COLLISION", "GOAL_FOOTPRINT_COLLISION", "WORLD_BOUNDARY"}
    if any(issue["kind"] in collision_issues for issue in preflight["issues"]):
        return _path_result(False, [], 0, resolution_m, robot_radius_m, minimum_navigation_clearance_m,
                            "INVALID_START_GOAL_OR_WORLD")

    inflation = robot_radius_m + minimum_navigation_clearance_m
    limit = world_half_extent_m - inflation
    if limit <= 0:
        return _path_result(False, [], 0, resolution_m, robot_radius_m, minimum_navigation_clearance_m,
                            "NO_USABLE_WORLD_INTERIOR")
    count = int((2 * limit) // resolution_m) + 1
    coordinates = [-limit + index * resolution_m for index in range(count)]
    boxes = [box for obstacle in record["obstacles"] for box in obstacle_boxes(obstacle, inflation)]

    def nearest(point: tuple[float, float]) -> tuple[int, int]:
        return (min(range(count), key=lambda i: abs(coordinates[i] - point[0])),
                min(range(count), key=lambda i: abs(coordinates[i] - point[1])))

    def free(cell: tuple[int, int]) -> bool:
        point = (coordinates[cell[0]], coordinates[cell[1]])
        return not any(point_in_box(point, box) for box in boxes)

    start = nearest((float(record["start"]["x"]), float(record["start"]["y"])))
    goal = nearest((float(record["goal"]["x"]), float(record["goal"]["y"])))
    if not free(start) or not free(goal):
        return _path_result(False, [], 0, resolution_m, robot_radius_m, minimum_navigation_clearance_m,
                            "GRID_ENDPOINT_OCCUPIED")
    queue = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while queue and goal not in parent:
        cell = queue.popleft()
        for nxt in ((cell[0] + 1, cell[1]), (cell[0] - 1, cell[1]),
                    (cell[0], cell[1] + 1), (cell[0], cell[1] - 1)):
            if 0 <= nxt[0] < count and 0 <= nxt[1] < count and nxt not in parent and free(nxt):
                parent[nxt] = cell
                queue.append(nxt)
    if goal not in parent:
        return _path_result(False, [], len(parent), resolution_m, robot_radius_m, minimum_navigation_clearance_m,
                            "NO_4_CONNECTED_PATH_AT_RECORDED_RESOLUTION")
    cells = []
    cursor: tuple[int, int] | None = goal
    while cursor is not None:
        cells.append(cursor)
        cursor = parent[cursor]
    cells.reverse()
    path = [[coordinates[x], coordinates[y]] for x, y in cells]
    return _path_result(True, path, len(parent), resolution_m, robot_radius_m, minimum_navigation_clearance_m,
                        "PATH_FOUND_AT_RECORDED_RESOLUTION")


def _path_result(exists: bool, path: list[list[float]], explored: int, resolution: float,
                 radius: float, clearance: float, reason: str) -> dict[str, Any]:
    return {
        "START_GOAL_VALID": reason not in {"INVALID_START_GOAL_OR_WORLD", "GRID_ENDPOINT_OCCUPIED", "NO_USABLE_WORLD_INTERIOR"},
        "GEOMETRIC_PATH_EXISTS": exists,
        "KINEMATICALLY_EXECUTABLE": "UNKNOWN_KINEMATIC",
        "OBSERVATION_LOCAL_POLICY_SOLVABLE": "UNKNOWN_POLICY_SOLVABILITY",
        "reason": reason,
        "path_xy": path,
        "explored_cell_count": explored,
        "resolution_m": resolution,
        "inflation_m": radius + clearance,
        "assumptions": ["static 2-D oriented-box collision geometry", "four-connected grid", "circular planning footprint"],
    }


def resolution_sensitivity(
    record: dict[str, Any], world_half_extent_m: float, robot_radius_m: float,
    resolutions_m: tuple[float, ...], minimum_navigation_clearance_m: float = .20,
) -> dict[str, Any]:
    if not resolutions_m:
        raise ValueError("at least one resolution is required")
    results = [geometric_path_check(record, world_half_extent_m, robot_radius_m, value,
                                    minimum_navigation_clearance_m) for value in resolutions_m]
    outcomes = {result["GEOMETRIC_PATH_EXISTS"] for result in results}
    return {"resolution_sensitive": len(outcomes) > 1, "results": results,
            "interpretation": "DISCRETIZATION_SENSITIVE" if len(outcomes) > 1 else "CONSISTENT_AT_TESTED_RESOLUTIONS"}
