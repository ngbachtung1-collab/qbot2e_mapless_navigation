#!/usr/bin/env python3
"""Generate deterministic, frozen scenarios for the real-test harness."""

from __future__ import annotations

import argparse
import math
import random
from collections import deque
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from validate_scenarios import InputContractError, validate_input_contract
except ModuleNotFoundError:  # Imported as real_test.tools.generate_scenarios.
    from real_test.tools.validate_scenarios import InputContractError, validate_input_contract


REAL_TEST_DIRECTORY = Path(__file__).resolve().parents[1]
DEFAULT_PARAMETER_PATH = REAL_TEST_DIRECTORY / "parameter.yaml"
DEFAULT_OBSTACLE_LIBRARY_PATH = REAL_TEST_DIRECTORY / "obstacle_library.yaml"
DEFAULT_OUTPUT_PATH = REAL_TEST_DIRECTORY / "scenarios" / "scenarios.yaml"
SUPPORTED_LIBRARY_KEYS = (
    "small_box", "medium_box", "large_box", "long_bar", "l_shape", "v_shape"
)


class ScenarioGenerationError(ValueError):
    """Raised when configuration or deterministic placement is invalid."""


@dataclass(frozen=True)
class Rectangle:
    x: float
    y: float
    half_x: float
    half_y: float
    yaw: float


@dataclass(frozen=True)
class Settings:
    count: int
    base_seed: int
    half_width: float
    half_height: float
    obstacle_clearance: float
    start_keepout: float
    goal_keepout: float
    boundary_keepout: float
    robot_radius: float
    max_attempts: int
    stages: tuple[Mapping[str, Any], ...]
    extension: Mapping[str, Any]


def _load_yaml_mapping(path: Path) -> Mapping[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ScenarioGenerationError(f"Unable to load YAML file {path}: {error}") from error
    if not isinstance(document, Mapping):
        raise ScenarioGenerationError(f"Expected a YAML mapping in {path}")
    return document


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ScenarioGenerationError(f"{label} must be a positive number")
    return float(value)


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ScenarioGenerationError(f"{label} must be a positive integer")
    return value


def _validate_size(size: Any, label: str) -> None:
    if not isinstance(size, list) or len(size) != 3:
        raise ScenarioGenerationError(f"{label}.size_xyz must contain three numbers")
    for value in size:
        _positive_number(value, f"{label}.size_xyz value")


def load_obstacle_library(
    library_path: str | Path = DEFAULT_OBSTACLE_LIBRARY_PATH,
) -> dict[str, dict[str, Any]]:
    """Load and validate the six geometry records used during generation."""
    obstacles = _load_yaml_mapping(Path(library_path)).get("obstacles")
    if not isinstance(obstacles, Mapping):
        raise ScenarioGenerationError("obstacle_library.yaml.obstacles must be a mapping")
    if set(obstacles) != set(SUPPORTED_LIBRARY_KEYS):
        raise ScenarioGenerationError(
            "obstacle library keys must be exactly " + ", ".join(SUPPORTED_LIBRARY_KEYS)
        )
    validated: dict[str, dict[str, Any]] = {}
    for name in SUPPORTED_LIBRARY_KEYS:
        geometry = obstacles[name]
        label = f"obstacles.{name}"
        if not isinstance(geometry, Mapping):
            raise ScenarioGenerationError(f"{label} must be a mapping")
        if geometry.get("primitive") == "box":
            _validate_size(geometry.get("size_xyz"), label)
        elif geometry.get("primitive") == "composite":
            members = geometry.get("members")
            if not isinstance(members, list) or not members:
                raise ScenarioGenerationError(f"{label}.members must be a non-empty list")
            for member_index, member in enumerate(members):
                member_label = f"{label}.members[{member_index}]"
                if not isinstance(member, Mapping) or member.get("type") != "box":
                    raise ScenarioGenerationError(f"{member_label} must be a box mapping")
                _validate_size(member.get("size_xyz"), member_label)
                pose = member.get("local_pose")
                if (
                    not isinstance(pose, list) or len(pose) != 6
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pose)
                ):
                    raise ScenarioGenerationError(f"{member_label}.local_pose must contain six numbers")
        else:
            raise ScenarioGenerationError(f"{label}.primitive must be 'box' or 'composite'")
        validated[name] = deepcopy(dict(geometry))
    return validated


def copy_obstacle_geometry(
    obstacle_type: str,
    library_path: str | Path = DEFAULT_OBSTACLE_LIBRARY_PATH,
) -> dict[str, Any]:
    library = load_obstacle_library(library_path)
    try:
        return deepcopy(library[obstacle_type])
    except KeyError as error:
        raise ScenarioGenerationError(f"unknown obstacle type {obstacle_type!r}") from error


def validate_generation_count(
    count: int, parameter_path: str | Path = DEFAULT_PARAMETER_PATH
) -> int:
    generation = _load_yaml_mapping(Path(parameter_path)).get("scenario_generation")
    if not isinstance(generation, Mapping):
        raise ScenarioGenerationError("parameter.yaml.scenario_generation must be a mapping")
    maximum = _positive_integer(generation.get("max_count"), "scenario_generation.max_count")
    requested = _positive_integer(count, "scenario count")
    if requested > maximum:
        raise ScenarioGenerationError(
            f"requested scenario count {requested} exceeds configured maximum {maximum}"
        )
    return requested


def _settings(parameter_path: Path, requested_count: int | None) -> Settings:
    parameters = _load_yaml_mapping(parameter_path)
    generation = parameters.get("scenario_generation")
    placement = parameters.get("placement")
    instances = parameters.get("instances")
    if not isinstance(generation, Mapping) or not isinstance(placement, Mapping):
        raise ScenarioGenerationError("parameter.yaml requires scenario_generation and placement mappings")
    if not isinstance(instances, Mapping) or not instances:
        raise ScenarioGenerationError("parameter.yaml.instances must be a non-empty mapping")
    count = validate_generation_count(
        generation.get("default_count") if requested_count is None else requested_count,
        parameter_path,
    )
    if generation.get("freeze_generated_layouts") is not True:
        raise ScenarioGenerationError("scenario_generation.freeze_generated_layouts must be true")
    widths, heights = [], []
    for name, instance in instances.items():
        if not isinstance(instance, Mapping):
            raise ScenarioGenerationError(f"instances.{name} must be a mapping")
        widths.append(_positive_number(instance.get("width_m"), f"instances.{name}.width_m"))
        heights.append(_positive_number(instance.get("height_m"), f"instances.{name}.height_m"))
    stages = generation.get("stages")
    extension = generation.get("optional_extension")
    if not isinstance(stages, list) or not all(isinstance(stage, Mapping) for stage in stages):
        raise ScenarioGenerationError("scenario_generation.stages must be a list of mappings")
    if not isinstance(extension, Mapping):
        raise ScenarioGenerationError("scenario_generation.optional_extension must be a mapping")
    bindings = _load_yaml_mapping(REAL_TEST_DIRECTORY / "interface_bindings.yaml")
    robot_radius = _positive_number(bindings["episode"]["robot_radius_m"], "episode.robot_radius_m")
    robot_clearance = _positive_number(placement.get("robot_clearance_m"), "placement.robot_clearance_m")
    return Settings(
        count=count,
        base_seed=_positive_integer(generation.get("base_seed"), "scenario_generation.base_seed"),
        half_width=min(widths) / 2.0,
        half_height=min(heights) / 2.0,
        obstacle_clearance=_positive_number(placement.get("obstacle_clearance_m"), "placement.obstacle_clearance_m"),
        start_keepout=max(robot_radius + robot_clearance, _positive_number(placement.get("start_keepout_m"), "placement.start_keepout_m")),
        goal_keepout=max(robot_radius + robot_clearance, _positive_number(placement.get("goal_keepout_m"), "placement.goal_keepout_m")),
        boundary_keepout=_positive_number(placement.get("boundary_keepout_m"), "placement.boundary_keepout_m"),
        robot_radius=robot_radius,
        max_attempts=_positive_integer(placement.get("max_sampling_attempts_per_obstacle"), "placement.max_sampling_attempts_per_obstacle"),
        stages=tuple(stages),
        extension=extension,
    )


def _obstacle_count(index: int, settings: Settings, rng: random.Random) -> int:
    for stage in settings.stages:
        if int(stage["first_id"]) <= index <= int(stage["last_id"]):
            return _positive_integer(stage.get("obstacle_count"), "stage.obstacle_count")
    extension = settings.extension
    if int(extension["first_id"]) <= index <= int(extension["last_id"]):
        minimum = _positive_integer(extension.get("obstacle_count_min"), "optional_extension.obstacle_count_min")
        maximum = _positive_integer(extension.get("obstacle_count_max"), "optional_extension.obstacle_count_max")
        if minimum > maximum:
            raise ScenarioGenerationError("optional extension obstacle range is reversed")
        return rng.randint(minimum, maximum)
    raise ScenarioGenerationError(f"scenario index {index} has no configured stage")


def _sample_start_goal(
    index: int, settings: Settings, rng: random.Random,
) -> tuple[dict[str, float], dict[str, float]]:
    """Sample one deterministic endpoint pair without changing frozen prefixes."""
    extension = settings.extension
    scramble_from = extension.get("scramble_start_goal_from_id")
    scramble = isinstance(scramble_from, int) and index >= scramble_from
    limit_x = settings.half_width - settings.boundary_keepout
    limit_y = settings.half_height - settings.boundary_keepout
    if not scramble:
        start = {"x": 0.0, "y": 0.0, "yaw": round(rng.uniform(-math.pi, math.pi), 9)}
        bearing, distance = rng.uniform(-math.pi, math.pi), rng.uniform(1.35, 2.05)
        return start, {
            "x": round(distance * math.cos(bearing), 9),
            "y": round(distance * math.sin(bearing), 9),
        }
    for _ in range(settings.max_attempts):
        start = {
            "x": round(rng.uniform(-limit_x, limit_x), 9),
            "y": round(rng.uniform(-limit_y, limit_y), 9),
            "yaw": round(rng.uniform(-math.pi, math.pi), 9),
        }
        bearing, distance = rng.uniform(-math.pi, math.pi), rng.uniform(1.35, 2.05)
        goal = {
            "x": round(start["x"] + distance * math.cos(bearing), 9),
            "y": round(start["y"] + distance * math.sin(bearing), 9),
        }
        if abs(goal["x"]) <= limit_x and abs(goal["y"]) <= limit_y:
            return start, goal
    raise ScenarioGenerationError(f"unable to sample in-bounds scrambled endpoints for S{index:03d}")


def _rectangles(
    obstacle: Mapping[str, Any],
    library: Mapping[str, Mapping[str, Any]],
    expansion: float = 0.0,
) -> tuple[Rectangle, ...]:
    geometry = library[obstacle["library_key"]]
    x, y, yaw = float(obstacle["x"]), float(obstacle["y"]), float(obstacle["yaw"])
    if geometry["primitive"] == "box":
        size = geometry["size_xyz"]
        return (Rectangle(x, y, float(size[0]) / 2 + expansion, float(size[1]) / 2 + expansion, yaw),)
    result = []
    for member in geometry["members"]:
        pose, size = member["local_pose"], member["size_xyz"]
        cosine, sine = math.cos(yaw), math.sin(yaw)
        member_x = x + cosine * float(pose[0]) - sine * float(pose[1])
        member_y = y + sine * float(pose[0]) + cosine * float(pose[1])
        member_yaw = yaw + math.radians(float(pose[5]) + float(member.get("local_yaw_deg", 0.0)))
        result.append(Rectangle(member_x, member_y, float(size[0]) / 2 + expansion, float(size[1]) / 2 + expansion, member_yaw))
    return tuple(result)


def _corners(rectangle: Rectangle) -> tuple[tuple[float, float], ...]:
    cosine, sine = math.cos(rectangle.yaw), math.sin(rectangle.yaw)
    return tuple(
        (rectangle.x + cosine * dx - sine * dy, rectangle.y + sine * dx + cosine * dy)
        for dx, dy in ((-rectangle.half_x, -rectangle.half_y), (rectangle.half_x, -rectangle.half_y), (rectangle.half_x, rectangle.half_y), (-rectangle.half_x, rectangle.half_y))
    )


def _rectangles_overlap(first: Rectangle, second: Rectangle) -> bool:
    first_corners, second_corners = _corners(first), _corners(second)
    axes = (
        (math.cos(first.yaw), math.sin(first.yaw)), (-math.sin(first.yaw), math.cos(first.yaw)),
        (math.cos(second.yaw), math.sin(second.yaw)), (-math.sin(second.yaw), math.cos(second.yaw)),
    )
    for axis_x, axis_y in axes:
        first_projection = [x * axis_x + y * axis_y for x, y in first_corners]
        second_projection = [x * axis_x + y * axis_y for x, y in second_corners]
        if max(first_projection) < min(second_projection) or max(second_projection) < min(first_projection):
            return False
    return True


def _point_overlaps_rectangle(x: float, y: float, radius: float, rectangle: Rectangle) -> bool:
    return _point_rectangle_distance(x, y, rectangle) <= radius


def _point_rectangle_distance(x: float, y: float, rectangle: Rectangle) -> float:
    """Distance to the filled oriented rectangle (zero inside)."""
    delta_x, delta_y = x - rectangle.x, y - rectangle.y
    cosine, sine = math.cos(rectangle.yaw), math.sin(rectangle.yaw)
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    outside_x = max(abs(local_x) - rectangle.half_x, 0.0)
    outside_y = max(abs(local_y) - rectangle.half_y, 0.0)
    return math.hypot(outside_x, outside_y)


def _rectangle_distance(first: Rectangle, second: Rectangle) -> float:
    """Exact planar edge gap, including rotated boxes and containment."""
    if _rectangles_overlap(first, second):
        return 0.0
    return min(
        *(_point_rectangle_distance(x, y, second) for x, y in _corners(first)),
        *(_point_rectangle_distance(x, y, first) for x, y in _corners(second)),
    )


def _inside_boundary(rectangles: Sequence[Rectangle], settings: Settings) -> bool:
    limit_x = settings.half_width - settings.boundary_keepout
    limit_y = settings.half_height - settings.boundary_keepout
    return all(abs(x) <= limit_x and abs(y) <= limit_y for rectangle in rectangles for x, y in _corners(rectangle))


def _candidate_is_valid(
    candidate: Mapping[str, Any], accepted: Sequence[Mapping[str, Any]],
    start: Mapping[str, float], goal: Mapping[str, float],
    library: Mapping[str, Mapping[str, Any]], settings: Settings,
) -> bool:
    rectangles = _rectangles(candidate, library)
    if not _inside_boundary(rectangles, settings):
        return False
    if any(
        _point_overlaps_rectangle(start["x"], start["y"], settings.start_keepout, rectangle)
        or _point_overlaps_rectangle(goal["x"], goal["y"], settings.goal_keepout, rectangle)
        for rectangle in rectangles
    ):
        return False
    return not any(
        _rectangle_distance(new_rectangle, existing_rectangle) <= settings.obstacle_clearance
        for obstacle in accepted
        for new_rectangle in rectangles
        for existing_rectangle in _rectangles(obstacle, library)
    )


def _route_exists(
    start: Mapping[str, float], goal: Mapping[str, float],
    obstacles: Sequence[Mapping[str, Any]],
    library: Mapping[str, Mapping[str, Any]], settings: Settings,
) -> bool:
    """Pre-freeze robot-inflated occupancy guard; Task 07 owns full validation."""
    resolution = 0.10
    robot_radius = settings.robot_radius
    limit_x, limit_y = settings.half_width - robot_radius, settings.half_height - robot_radius
    columns = int(math.floor(2 * limit_x / resolution)) + 1
    rows = int(math.floor(2 * limit_y / resolution)) + 1
    rectangles = tuple(rectangle for obstacle in obstacles for rectangle in _rectangles(obstacle, library))

    def point(cell: tuple[int, int]) -> tuple[float, float]:
        return -limit_x + cell[0] * resolution, -limit_y + cell[1] * resolution

    def cell_for(position: Mapping[str, float]) -> tuple[int, int]:
        return (
            min(columns - 1, max(0, round((position["x"] + limit_x) / resolution))),
            min(rows - 1, max(0, round((position["y"] + limit_y) / resolution))),
        )

    def occupied(cell: tuple[int, int]) -> bool:
        x, y = point(cell)
        return any(_point_overlaps_rectangle(x, y, robot_radius, rectangle) for rectangle in rectangles)

    start_cell, goal_cell = cell_for(start), cell_for(goal)
    if occupied(start_cell) or occupied(goal_cell):
        return False
    frontier, visited = deque([start_cell]), {start_cell}
    while frontier:
        cell = frontier.popleft()
        if cell == goal_cell:
            return True
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            neighbour = cell[0] + dx, cell[1] + dy
            if 0 <= neighbour[0] < columns and 0 <= neighbour[1] < rows and neighbour not in visited and not occupied(neighbour):
                visited.add(neighbour)
                frontier.append(neighbour)
    return False


def _generate_record(
    index: int, settings: Settings, library: Mapping[str, Mapping[str, Any]], parameter_path: Path
) -> dict[str, Any]:
    scenario_seed = settings.base_seed + index
    rng = random.Random(scenario_seed)
    obstacle_count = _obstacle_count(index, settings, rng)
    limit_x = settings.half_width - settings.boundary_keepout
    limit_y = settings.half_height - settings.boundary_keepout
    for _scenario_attempt in range(settings.max_attempts):
        start, goal = _sample_start_goal(index, settings, rng)
        obstacles: list[dict[str, Any]] = []
        for obstacle_index in range(1, obstacle_count + 1):
            for _ in range(settings.max_attempts):
                candidate = {
                    "obstacle_id": f"O{obstacle_index:02d}",
                    "library_key": rng.choice(SUPPORTED_LIBRARY_KEYS),
                    "x": round(rng.uniform(-limit_x, limit_x), 9),
                    "y": round(rng.uniform(-limit_y, limit_y), 9),
                    "yaw": round(rng.uniform(-math.pi, math.pi), 9),
                }
                if _candidate_is_valid(candidate, obstacles, start, goal, library, settings):
                    obstacles.append(candidate)
                    break
            else:
                break
        if len(obstacles) != obstacle_count:
            continue
        record = {
            "scenario_id": f"S{index:03d}", "seed": scenario_seed,
            "start": start, "goal": goal, "obstacles": obstacles,
        }
        try:
            validate_input_contract(record, parameter_path=parameter_path)
        except InputContractError as error:
            raise ScenarioGenerationError(str(error)) from error
        if _route_exists(start, goal, obstacles, library, settings):
            return record
    raise ScenarioGenerationError(f"unable to place validator-PASS layout for S{index:03d}")


def generate_scenarios(
    count: int | None = None,
    parameter_path: str | Path = DEFAULT_PARAMETER_PATH,
    library_path: str | Path = DEFAULT_OBSTACLE_LIBRARY_PATH,
) -> dict[str, Any]:
    """Return deterministic records without mutating the process-global RNG."""
    parameter = Path(parameter_path)
    settings = _settings(parameter, count)
    library = load_obstacle_library(library_path)
    records = [_generate_record(index, settings, library, parameter) for index in range(1, settings.count + 1)]
    return {
        "schema_version": 1,
        "base_seed": settings.base_seed,
        "scenario_count": settings.count,
        "common_scenario_region": {
            "min_x": round(-settings.half_width + settings.boundary_keepout, 9),
            "max_x": round(settings.half_width - settings.boundary_keepout, 9),
            "min_y": round(-settings.half_height + settings.boundary_keepout, 9),
            "max_y": round(settings.half_height - settings.boundary_keepout, 9),
        },
        "scenarios": records,
    }


def write_scenarios(document: Mapping[str, Any], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(dict(document), sort_keys=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--parameter", type=Path, default=DEFAULT_PARAMETER_PATH)
    parser.add_argument("--obstacle-library", type=Path, default=DEFAULT_OBSTACLE_LIBRARY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    arguments = parser.parse_args()
    document = generate_scenarios(arguments.count, arguments.parameter, arguments.obstacle_library)
    write_scenarios(document, arguments.output)
    print(f"froze {document['scenario_count']} deterministic scenarios in {arguments.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ScenarioGenerationError as error:
        raise SystemExit(f"error: {error}") from error
