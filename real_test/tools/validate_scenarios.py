#!/usr/bin/env python3
"""Validation helpers for frozen real-test scenario records.

This module checks raw scenario geometry only.  Actor-input normalization remains
owned by the production observation publisher named in interface_bindings.yaml.
"""

from __future__ import annotations

import math
import hashlib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import yaml


REAL_TEST_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_PARAMETER_PATH = REAL_TEST_DIRECTORY / "parameter.yaml"
DEFAULT_BINDINGS_PATH = REAL_TEST_DIRECTORY / "interface_bindings.yaml"
DEFAULT_SCENARIOS_PATH = REAL_TEST_DIRECTORY / "scenarios" / "scenarios.yaml"
DEFAULT_LIBRARY_PATH = REAL_TEST_DIRECTORY / "obstacle_library.yaml"
DEFAULT_MANIFEST_PATH = REAL_TEST_DIRECTORY / "evaluation_manifest.yaml"

# Task 03 requires every input component and its production transform to remain
# explicitly bound.  These paths are checked whenever the contract is loaded.
REQUIRED_BINDING_PATHS = (
    "observation.goal_distance_variable",
    "observation.goal_angle_variable",
    "observation.depth_sector_variable",
    "observation.linear_velocity_variable",
    "observation.angular_velocity_variable",
    "history.history_variable",
    "history.history_length",
    "history.observation_dim",
    "normalization.goal_distance_function",
    "normalization.goal_distance_max_raw",
    "normalization.goal_distance_clip",
    "normalization.goal_angle_function",
    "normalization.depth_function",
    "normalization.velocity_function",
)


class InputContractError(ValueError):
    """Raised when a scenario or configuration violates the trained contract."""


class ScenarioValidationError(ValueError):
    """Raised when frozen scenario geometry is not physically feasible."""


@dataclass(frozen=True)
class ValidationSummary:
    scenario_count: int
    geometrically_valid_count: int
    route_valid_count: int
    scenario_checksum: str


def _load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise InputContractError(f"Unable to load YAML file {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise InputContractError(f"Expected a YAML mapping in {path}")
    return document


def _binding(document: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = document
    for component in dotted_path.split("."):
        if not isinstance(value, Mapping) or component not in value:
            raise InputContractError(f"Missing production binding: {dotted_path}")
        value = value[component]
    if value is None or value == "":
        raise InputContractError(f"Unresolved production binding: {dotted_path}")
    return value


def load_input_contract(
    parameter_path: str | Path = DEFAULT_PARAMETER_PATH,
    bindings_path: str | Path = DEFAULT_BINDINGS_PATH,
) -> Mapping[str, Any]:
    """Load and verify the test contract against authoritative bindings."""

    parameters = _load_yaml_mapping(Path(parameter_path))
    bindings = _load_yaml_mapping(Path(bindings_path))
    for dotted_path in REQUIRED_BINDING_PATHS:
        _binding(bindings, dotted_path)

    contract = parameters.get("input_contract")
    if not isinstance(contract, Mapping):
        raise InputContractError("parameter.yaml.input_contract must be a mapping")

    locked_values = {
        "goal_distance_max_raw": _binding(
            bindings, "normalization.goal_distance_max_raw"
        ),
        "goal_distance_clip": _binding(bindings, "normalization.goal_distance_clip"),
        "history_length": _binding(bindings, "history.history_length"),
        "observation_dim": _binding(bindings, "history.observation_dim"),
    }
    for name, source_value in locked_values.items():
        if contract.get(name) != source_value:
            raise InputContractError(
                f"input_contract.{name}={contract.get(name)!r} does not match "
                f"production binding {source_value!r}"
            )

    required_flags = {
        "enforce_initial_goal_distance": True,
        "enforce_start_goal_pair_equivalence": True,
        "alter_production_normalization": False,
    }
    for name, required_value in required_flags.items():
        if contract.get(name) is not required_value:
            raise InputContractError(
                f"input_contract.{name} must be {required_value!r}"
            )
    return contract


def _point_xy(point: Any, label: str) -> tuple[float, float]:
    if isinstance(point, Mapping):
        try:
            raw_x, raw_y = point["x"], point["y"]
        except KeyError as error:
            raise InputContractError(f"ScenarioRecord.{label} requires x and y") from error
    elif isinstance(point, Sequence) and not isinstance(point, (str, bytes)):
        if len(point) < 2:
            raise InputContractError(
                f"ScenarioRecord.{label} requires at least two coordinates"
            )
        raw_x, raw_y = point[0], point[1]
    else:
        try:
            raw_x, raw_y = point.x, point.y
        except AttributeError as error:
            raise InputContractError(
                f"ScenarioRecord.{label} must provide x and y coordinates"
            ) from error

    if isinstance(raw_x, bool) or isinstance(raw_y, bool):
        raise InputContractError(f"ScenarioRecord.{label} coordinates must be numeric")
    try:
        x, y = float(raw_x), float(raw_y)
    except (TypeError, ValueError) as error:
        raise InputContractError(
            f"ScenarioRecord.{label} coordinates must be numeric"
        ) from error
    if not math.isfinite(x) or not math.isfinite(y):
        raise InputContractError(f"ScenarioRecord.{label} coordinates must be finite")
    return x, y


def _start_and_goal(scenario_record: Any) -> tuple[Any, Any]:
    if isinstance(scenario_record, Mapping):
        try:
            return scenario_record["start"], scenario_record["goal"]
        except KeyError as error:
            raise InputContractError("ScenarioRecord requires start and goal") from error
    try:
        return scenario_record.start, scenario_record.goal
    except AttributeError as error:
        raise InputContractError("ScenarioRecord requires start and goal") from error


def raw_goal_distance(scenario_record: Any) -> float:
    """Return the unscaled start-to-goal distance for a ScenarioRecord."""

    start, goal = _start_and_goal(scenario_record)
    start_x, start_y = _point_xy(start, "start")
    goal_x, goal_y = _point_xy(goal, "goal")
    return math.hypot(goal_x - start_x, goal_y - start_y)


def validate_input_contract(
    scenario_record: Any,
    parameter_path: str | Path = DEFAULT_PARAMETER_PATH,
    bindings_path: str | Path = DEFAULT_BINDINGS_PATH,
) -> float:
    """Reject a record outside the production raw goal-distance domain.

    Returns the raw distance for callers that need validation evidence.  No actor
    input is normalized, rescaled, or clipped here.
    """

    contract = load_input_contract(parameter_path, bindings_path)
    distance = raw_goal_distance(scenario_record)
    maximum = float(contract["goal_distance_max_raw"])
    if distance > maximum:
        raise InputContractError(
            f"raw goal distance {distance:.17g} exceeds production maximum "
            f"{maximum:.17g}"
        )
    return distance


def _generation_geometry():
    """Import the accepted Task 06 geometry primitives without copying them."""
    try:
        from generate_scenarios import (
            _corners,
            _point_overlaps_rectangle,
            _rectangles,
            _rectangles_overlap,
            _settings,
            load_obstacle_library,
        )
    except ModuleNotFoundError:
        from real_test.tools.generate_scenarios import (
            _corners,
            _point_overlaps_rectangle,
            _rectangles,
            _rectangles_overlap,
            _settings,
            load_obstacle_library,
        )
    return (
        _corners,
        _point_overlaps_rectangle,
        _rectangles,
        _rectangles_overlap,
        _settings,
        load_obstacle_library,
    )


def validate_record_clearances(
    record: Mapping[str, Any],
    parameter_path: str | Path = DEFAULT_PARAMETER_PATH,
    library_path: str | Path = DEFAULT_LIBRARY_PATH,
) -> dict[str, float | None]:
    """Reject unsafe pairwise gaps before freeze and again before launch.

    Gaps are Euclidean distances between filled shapes, not model origins.
    Members of one L/V obstacle may intentionally meet; distinct obstacles
    must satisfy the bound for every cross-obstacle member pair.
    """
    try:
        from generate_scenarios import _rectangle_distance, _point_rectangle_distance
    except ModuleNotFoundError:
        from real_test.tools.generate_scenarios import _rectangle_distance, _point_rectangle_distance
    corners, _, rectangles_for, _, settings_for, library_loader = _generation_geometry()
    settings = settings_for(Path(parameter_path), None)
    library = library_loader(library_path)
    label = record.get("scenario_id", "scenario")
    start, goal = _start_and_goal(record)
    endpoints = {"start": _point_xy(start, "start"), "goal": _point_xy(goal, "goal")}
    for name, (x, y) in endpoints.items():
        if abs(x) > settings.half_width - settings.boundary_keepout or abs(y) > settings.half_height - settings.boundary_keepout:
            raise ScenarioValidationError(f"{label} {name} outside common region")
    obstacles = record.get("obstacles")
    if not isinstance(obstacles, list) or not obstacles:
        raise ScenarioValidationError(f"{label} requires a non-empty obstacle list")
    groups = []
    minima = {"obstacle_gap_m": math.inf, "start_robot_gap_m": math.inf, "goal_robot_gap_m": math.inf}
    for index, obstacle in enumerate(obstacles, 1):
        name = f"O{index:02d}"
        if not isinstance(obstacle, Mapping) or obstacle.get("obstacle_id") != name or obstacle.get("library_key") not in library:
            raise ScenarioValidationError(f"{label} malformed obstacle {name}")
        if any(isinstance(obstacle.get(key), bool) or not isinstance(obstacle.get(key), (float, int)) or not math.isfinite(obstacle[key]) for key in ("x", "y", "yaw")):
            raise ScenarioValidationError(f"{label} {name} has invalid coordinates")
        rectangles = rectangles_for(obstacle, library)
        for rectangle in rectangles:
            if any(abs(x) > settings.half_width - settings.boundary_keepout or abs(y) > settings.half_height - settings.boundary_keepout for x, y in corners(rectangle)):
                raise ScenarioValidationError(f"{label} {name} violates boundary keepout")
            for endpoint, (x, y) in endpoints.items():
                distance = _point_rectangle_distance(x, y, rectangle)
                gap = distance - settings.robot_radius
                key = f"{endpoint}_robot_gap_m"
                minima[key] = min(minima[key], gap)
                bound = settings.start_keepout if endpoint == "start" else settings.goal_keepout
                if distance <= bound:
                    raise ScenarioValidationError(
                        f"{label} {name} {endpoint} robot gap {gap:.6f} m must exceed {bound - settings.robot_radius:.6f} m"
                    )
        for other_index, other_group in enumerate(groups, 1):
            gap = min(_rectangle_distance(a, b) for a in rectangles for b in other_group)
            minima["obstacle_gap_m"] = min(minima["obstacle_gap_m"], gap)
            if gap <= settings.obstacle_clearance:
                raise ScenarioValidationError(
                    f"{label} O{other_index:02d}/{name} obstacle gap {gap:.6f} m must exceed {settings.obstacle_clearance:.6f} m"
                )
        groups.append(rectangles)
    return {key: None if value == math.inf else value for key, value in minima.items()}


def _world_usable_size(world_path: Path) -> tuple[float, float]:
    """Measure usable width/height from the inner faces of the four SDF walls."""
    try:
        root = ET.parse(world_path).getroot()
    except (OSError, ET.ParseError) as error:
        raise ScenarioValidationError(f"Unable to parse world {world_path}: {error}") from error
    wall_model = next(
        (model for model in root.findall(".//model") if model.get("name") == "boundary_walls"),
        None,
    )
    if wall_model is None:
        raise ScenarioValidationError(f"{world_path} has no boundary_walls model")

    faces: dict[str, float] = {}
    boundary_link = wall_model.find("./link[@name='boundary_link']")
    if boundary_link is None:
        raise ScenarioValidationError(f"{world_path} is missing boundary_link")
    for direction in ("north", "south", "east", "west"):
        name = f"{direction}_wall"
        collision = boundary_link.find(f"./collision[@name='{direction}_collision']")
        if collision is None:
            raise ScenarioValidationError(f"{world_path} is missing {direction}_collision")
        pose_text = collision.findtext("pose")
        size_text = collision.findtext("geometry/box/size")
        if pose_text is None or size_text is None:
            raise ScenarioValidationError(f"{world_path}:{name} lacks pose or box size")
        pose = [float(value) for value in pose_text.split()]
        size = [float(value) for value in size_text.split()]
        if len(pose) != 6 or len(size) != 3:
            raise ScenarioValidationError(f"{world_path}:{name} has malformed geometry")
        if name == "north_wall":
            faces[name] = pose[1] - size[1] / 2.0
        elif name == "south_wall":
            faces[name] = pose[1] + size[1] / 2.0
        elif name == "east_wall":
            faces[name] = pose[0] - size[0] / 2.0
        else:
            faces[name] = pose[0] + size[0] / 2.0
    return faces["east_wall"] - faces["west_wall"], faces["north_wall"] - faces["south_wall"]


def _route_exists_in_inflated_occupancy(
    start: Mapping[str, Any],
    goal: Mapping[str, Any],
    obstacles: Sequence[Mapping[str, Any]],
    library: Mapping[str, Mapping[str, Any]],
    half_width: float,
    half_height: float,
    robot_radius: float,
    resolution: float = 0.10,
) -> bool:
    """Return four-connected BFS reachability after robot-radius inflation."""
    _, point_overlaps, rectangles_for, _, _, _ = _generation_geometry()
    limit_x, limit_y = half_width - robot_radius, half_height - robot_radius
    columns = int(math.floor(2.0 * limit_x / resolution)) + 1
    rows = int(math.floor(2.0 * limit_y / resolution)) + 1
    rectangles = tuple(
        rectangle
        for obstacle in obstacles
        for rectangle in rectangles_for(obstacle, library)
    )

    def point(cell: tuple[int, int]) -> tuple[float, float]:
        return -limit_x + cell[0] * resolution, -limit_y + cell[1] * resolution

    def cell_for(position: Mapping[str, Any]) -> tuple[int, int]:
        x, y = _point_xy(position, "route endpoint")
        return (
            min(columns - 1, max(0, round((x + limit_x) / resolution))),
            min(rows - 1, max(0, round((y + limit_y) / resolution))),
        )

    def occupied(cell: tuple[int, int]) -> bool:
        x, y = point(cell)
        return any(
            point_overlaps(x, y, robot_radius, rectangle)
            for rectangle in rectangles
        )

    start_cell, goal_cell = cell_for(start), cell_for(goal)
    if occupied(start_cell) or occupied(goal_cell):
        return False
    frontier = deque([start_cell])
    visited = {start_cell}
    while frontier:
        cell = frontier.popleft()
        if cell == goal_cell:
            return True
        for delta_x, delta_y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour = cell[0] + delta_x, cell[1] + delta_y
            if (
                0 <= neighbour[0] < columns
                and 0 <= neighbour[1] < rows
                and neighbour not in visited
                and not occupied(neighbour)
            ):
                visited.add(neighbour)
                frontier.append(neighbour)
    return False


def validate_frozen_scenarios(
    scenarios_path: str | Path = DEFAULT_SCENARIOS_PATH,
    parameter_path: str | Path = DEFAULT_PARAMETER_PATH,
    library_path: str | Path = DEFAULT_LIBRARY_PATH,
    bindings_path: str | Path = DEFAULT_BINDINGS_PATH,
) -> ValidationSummary:
    """Validate every frozen ScenarioRecord without running the actor or ROS."""
    scenario_file = Path(scenarios_path)
    parameter_file = Path(parameter_path)
    document = _load_yaml_mapping(scenario_file)
    parameters = _load_yaml_mapping(parameter_file)
    records = document.get("scenarios")
    instances = parameters.get("instances")
    placement = parameters.get("placement")
    generation = parameters.get("scenario_generation")
    region = document.get("common_scenario_region")
    if not isinstance(records, list) or not isinstance(instances, Mapping):
        raise ScenarioValidationError("scenarios and parameter instances are required")
    if not isinstance(placement, Mapping) or not isinstance(generation, Mapping):
        raise ScenarioValidationError("placement and scenario_generation are required")
    if not isinstance(region, Mapping):
        raise ScenarioValidationError("common_scenario_region is required")
    expected_count = int(generation["default_count"])
    if document.get("scenario_count") != expected_count or len(records) != expected_count:
        raise ScenarioValidationError(f"expected {expected_count} frozen scenarios")

    corners_for, point_overlaps, rectangles_for, rectangles_overlap, settings_for, library_loader = _generation_geometry()
    settings = settings_for(parameter_file, expected_count)
    library = library_loader(library_path)
    world_sizes: dict[str, tuple[float, float]] = {}
    for instance_name, instance in instances.items():
        if not isinstance(instance, Mapping):
            raise ScenarioValidationError(f"instances.{instance_name} must be a mapping")
        world_path = REAL_TEST_DIRECTORY / str(instance["world_file"])
        actual_size = _world_usable_size(world_path)
        configured_size = float(instance["width_m"]), float(instance["height_m"])
        if not all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(actual_size, configured_size)):
            raise ScenarioValidationError(
                f"{instance_name} SDF size {actual_size} differs from configuration {configured_size}"
            )
        world_sizes[str(instance_name)] = actual_size

    obstacle_clearance = float(placement["obstacle_clearance_m"])
    start_keepout = settings.start_keepout
    goal_keepout = settings.goal_keepout
    boundary_keepout = float(placement["boundary_keepout_m"])
    base_seed = int(document["base_seed"])
    for index, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            raise ScenarioValidationError(f"scenario {index} is not a mapping")
        label = f"S{index:03d}"
        if record.get("scenario_id") != label or record.get("seed") != base_seed + index:
            raise ScenarioValidationError(f"{label} has an invalid ID or seed")
        start, goal = _start_and_goal(record)
        start_x, start_y = _point_xy(start, "start")
        goal_x, goal_y = _point_xy(goal, "goal")
        for endpoint_name, x, y in (("start", start_x, start_y), ("goal", goal_x, goal_y)):
            if not (
                float(region["min_x"]) <= x <= float(region["max_x"])
                and float(region["min_y"]) <= y <= float(region["max_y"])
            ):
                raise ScenarioValidationError(f"{label} {endpoint_name} lies outside COMMON_SCENARIO_REGION")
        validate_input_contract(record, parameter_file, bindings_path)
        validate_record_clearances(record, parameter_file, library_path)
        obstacles = record.get("obstacles")
        if not isinstance(obstacles, list):
            raise ScenarioValidationError(f"{label}.obstacles must be a list")
        rectangles_by_obstacle = []
        for obstacle_index, obstacle in enumerate(obstacles, start=1):
            if not isinstance(obstacle, Mapping):
                raise ScenarioValidationError(f"{label} obstacle is not a mapping")
            if obstacle.get("obstacle_id") != f"O{obstacle_index:02d}":
                raise ScenarioValidationError(f"{label} has an invalid obstacle ID")
            if obstacle.get("library_key") not in library:
                raise ScenarioValidationError(f"{label} uses an unknown obstacle type")
            try:
                values = [float(obstacle[key]) for key in ("x", "y", "yaw")]
            except (KeyError, TypeError, ValueError) as error:
                raise ScenarioValidationError(f"{label} has malformed obstacle coordinates") from error
            if not all(math.isfinite(value) for value in values):
                raise ScenarioValidationError(f"{label} has non-finite obstacle coordinates")
            rectangles = rectangles_for(obstacle, library)
            rectangles_by_obstacle.append(rectangles)
            for rectangle in rectangles:
                if point_overlaps(start_x, start_y, start_keepout, rectangle):
                    raise ScenarioValidationError(f"{label} obstacle violates start keepout")
                if point_overlaps(goal_x, goal_y, goal_keepout, rectangle):
                    raise ScenarioValidationError(f"{label} obstacle violates goal keepout")
                for instance_name, (width, height) in world_sizes.items():
                    if any(
                        abs(x) > width / 2.0 - boundary_keepout
                        or abs(y) > height / 2.0 - boundary_keepout
                        for x, y in corners_for(rectangle)
                    ):
                        raise ScenarioValidationError(
                            f"{label} obstacle violates {instance_name} boundary keepout"
                        )
        if not _route_exists_in_inflated_occupancy(
            start,
            goal,
            obstacles,
            library,
            settings.half_width,
            settings.half_height,
            settings.robot_radius,
        ):
            raise ScenarioValidationError(f"{label} has no robot-inflated route")

    checksum = hashlib.sha256(scenario_file.read_bytes()).hexdigest()
    return ValidationSummary(len(records), len(records), len(records), checksum)


def write_evaluation_manifest(
    summary: ValidationSummary,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
) -> None:
    """Write checksum evidence only after all frozen records have passed."""
    manifest = {
        "schema_version": 1,
        "scenario_manifest": "scenarios/scenarios.yaml",
        "scenario_manifest_checksum_algorithm": "sha256",
        "scenario_manifest_checksum": summary.scenario_checksum,
        "scenario_count": summary.scenario_count,
        "geometrically_valid_count": summary.geometrically_valid_count,
        "route_valid_count": summary.route_valid_count,
        "route_validator": {
            "method": "four_connected_bfs",
            "resolution_m": 0.10,
            "robot_inflation_radius_m": 0.175,
        },
    }
    Path(manifest_path).write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )


def main() -> int:
    summary = validate_frozen_scenarios()
    write_evaluation_manifest(summary)
    print(
        f"validated {summary.geometrically_valid_count}/{summary.scenario_count} geometry; "
        f"{summary.route_valid_count}/{summary.scenario_count} routes; "
        f"sha256={summary.scenario_checksum}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (InputContractError, ScenarioValidationError) as error:
        raise SystemExit(f"error: {error}") from error
