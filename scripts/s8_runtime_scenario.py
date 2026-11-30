"""Fail-closed adapter from the approved S8 catalog to Sim09 ScenarioSpec."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from tld3_training_core import BoxFootprint, ObstaclePose, ScenarioSpec
from training_manager_scenario import ScenarioManager


class S8RuntimeScenarioError(ValueError):
    pass


CONTACT_SYSTEM_NAME = "gz::sim::systems::Contact"
SENSORS_SYSTEM_NAME = "gz::sim::systems::Sensors"


@dataclass(frozen=True)
class S8RuntimeScenario:
    spec: ScenarioSpec
    scenario_instance_id: str
    source_scenario_id: str
    configuration_hash: str
    catalog_sha256: str
    world_path: str
    world_sha256: str
    materialization_manifest_path: str
    dynamic_motion: dict[str, Any] | None = None


class FixedScenarioSampler:
    """ScenarioSampler-compatible source that never invents a new identity."""

    def __init__(self, scenario: ScenarioSpec) -> None:
        self._scenario = scenario

    @property
    def categories(self) -> tuple[str, ...]:
        return (self._scenario.category,)

    @property
    def maximum_curriculum_level(self) -> int:
        return 0

    def sample_training(self, *, max_curriculum_level: int | None = None) -> ScenarioSpec:
        del max_curriculum_level
        return self._scenario


class ApprovedPoolSampler:
    """Deterministic shuffled passes over certified training assets only.

    The optional obstacle-count schedule is an explicit user-selected
    sampling rule, not an inference that obstacle count measures difficulty.
    Legacy unranked selection remains available when the rule is disabled.
    """

    def __init__(self, manifest_path: Path, index_path: Path, seed: int, *,
                 obstacle_schedule_enabled: bool = False):
        self.manager = ScenarioManager(manifest_path, index_path)
        self._materialization_index_sha256 = _sha256(self.manager.materialization_index_path)
        rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line.strip()]
        self.ids = tuple(sorted(row["scenario_instance_id"] for row in rows
                                if row["partition"] == "TRAIN_POOL"))
        self._blockage_ids = tuple(sorted(row["scenario_instance_id"] for row in rows
                                         if row["partition"] == "TRAIN_POOL"
                                         and row.get("primary_family") == "FRONTAL_BLOCKAGE"))
        self._other_ids = tuple(item for item in self.ids if item not in set(self._blockage_ids))
        self.obstacle_schedule_enabled = bool(obstacle_schedule_enabled)
        self._obstacle_counts = {row["scenario_instance_id"]: len(row.get("obstacles", []))
                                 for row in rows if row["partition"] == "TRAIN_POOL"}
        if self.obstacle_schedule_enabled and not {1, 2, 3, 4}.issubset(self._obstacle_counts.values()):
            split_path = Path(__file__).resolve().parents[1] / 'dataset/scenario_design/four_obstacle_validation_test/split.json'
            try:
                split = json.loads(split_path.read_text())
                valid_split = (split.get('active') is True
                               and split.get('split_manifest_sha256') == self.manager.catalog_hash
                               and split.get('split_index_sha256') == self._materialization_index_sha256
                               and {1, 2, 3}.issubset(self._obstacle_counts.values())
                               and 4 not in self._obstacle_counts.values())
            except (OSError, ValueError, TypeError):
                valid_split = False
            if not valid_split:
                raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_REQUIRES_1_2_3_AND_4_OBSTACLE_LAYOUTS")
        self._schedule_stage: int | None = None
        if not self.ids:
            raise S8RuntimeScenarioError("EMPTY_TRAIN_POOL")
        self.seed = seed
        self._rng = random.Random(seed)
        self._remaining: list[str] = []
        self.current: S8RuntimeScenario | None = None
        self.draw_index = 0

    @staticmethod
    def obstacle_schedule_stage(environment_steps: int) -> int:
        if type(environment_steps) is not int or environment_steps < 0:
            raise S8RuntimeScenarioError("INVALID_OBSTACLE_SCHEDULE_ENVIRONMENT_STEPS")
        return 0 if environment_steps < 3000 else 1 if environment_steps < 23000 else 2

    def scheduled_ids(self, environment_steps: int) -> tuple[str, ...]:
        stage = self.obstacle_schedule_stage(environment_steps)
        allowed_counts = ((1,), (1, 2), (1, 2, 3, 4))[stage]
        return tuple(item for item in self.ids if self._obstacle_counts[item] in allowed_counts)

    @staticmethod
    def schedule_boundary_after_next_transition(environment_steps: int) -> bool:
        ApprovedPoolSampler.obstacle_schedule_stage(environment_steps)
        return environment_steps + 1 in (3000, 23000)

    def _new_pass(self, rng: random.Random, last: str | None,
                  allowed_ids: tuple[str, ...] | None = None) -> list[str]:
        """Keep all training scenes, modestly boost certified frontal cases.

        With 66 other and 16 frontal scenes, a pass has 22 frontal slots out
        of 88 (25%); repeated slots rotate through shuffled frontal IDs.
        Existing single-family catalogs keep the original one-each shuffle.
        """
        remaining = list(self.ids if allowed_ids is None else allowed_ids)
        eligible = set(remaining)
        blockage_ids = tuple(item for item in self._blockage_ids if item in eligible)
        other_ids = tuple(item for item in self._other_ids if item in eligible)
        # The user's reviewed-pool schedule requests equal coverage and no
        # additional goal-behind-obstacle boost. Preserve the legacy boost
        # only for callers that have not enabled this schedule.
        if blockage_ids and other_ids and not getattr(self, "obstacle_schedule_enabled", False):
            target = max(len(blockage_ids), round(len(other_ids) / 3))
            extra = target - len(blockage_ids)
            while extra:
                batch = list(blockage_ids)
                rng.shuffle(batch)
                take = min(extra, len(batch))
                remaining.extend(batch[:take])
                extra -= take
        rng.shuffle(remaining)
        if last is not None and len(set(remaining)) > 1 and remaining[-1] == last:
            replacement = next(i for i, item in enumerate(remaining[:-1]) if item != last)
            remaining[replacement], remaining[-1] = remaining[-1], remaining[replacement]
        return remaining

    def checkpoint_state(self) -> dict[str, Any]:
        """Record enough information to reconstruct this exact shuffled pass."""
        if self.obstacle_schedule_enabled:
            return {"schema_version": "approved-pool-obstacle-schedule-v1",
                    "catalog_hash": self.manager.catalog_hash,
                    "materialization_index_sha256": self._materialization_index_sha256,
                    "seed": self.seed, "draw_index": self.draw_index,
                    "schedule_boundaries": [3000, 23000], "schedule_stage": self._schedule_stage,
                    "rng_state": self._rng.getstate(), "remaining": list(self._remaining),
                    "current_scenario_instance_id": None if self.current is None else self.current.scenario_instance_id}
        return {
            "schema_version": ("approved-pool-frontal-boost-v2" if self._blockage_ids and self._other_ids
                               else "approved-pool-shuffle-v1"),
            "catalog_hash": self.manager.catalog_hash,
            "materialization_index_sha256": self._materialization_index_sha256,
            "seed": self.seed,
            "draw_index": self.draw_index,
            "current_scenario_instance_id": (
                None if self.current is None else self.current.scenario_instance_id
            ),
        }

    def restore_checkpoint_state(self, state: dict[str, Any]) -> None:
        """Rebuild the saved shuffle, rejecting mismatched assets or identity."""
        if self.obstacle_schedule_enabled:
            if not isinstance(state, dict) or state.get("schema_version") != "approved-pool-obstacle-schedule-v1":
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_CHECKPOINT_SCHEMA")
            if (state.get("catalog_hash") != self.manager.catalog_hash
                    or state.get("materialization_index_sha256") != self._materialization_index_sha256
                    or state.get("seed") != self.seed or state.get("schedule_boundaries") != [3000, 23000]):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_ASSETS_OR_POLICY_MISMATCH")
            stage, count, remaining = state.get("schedule_stage"), state.get("draw_index"), state.get("remaining")
            if stage not in (None, 0, 1, 2) or type(count) is not int or count < 0 or not isinstance(remaining, list):
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_CHECKPOINT_STATE")
            allowed = set() if stage is None else set(self.scheduled_ids((0, 3000, 23000)[stage]))
            if any(item not in allowed for item in remaining):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_INELIGIBLE_REMAINING")
            selected = state.get("current_scenario_instance_id")
            if (selected is None) != (count == 0) or (selected is not None and selected not in allowed):
                raise S8RuntimeScenarioError("POOL_SCHEDULE_CHECKPOINT_IDENTITY_MISMATCH")
            def as_tuple(value: Any) -> Any:
                return tuple(as_tuple(item) for item in value) if isinstance(value, list) else value
            rng = random.Random()
            try:
                rng.setstate(as_tuple(state["rng_state"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise S8RuntimeScenarioError("INVALID_POOL_SCHEDULE_RANDOM_STATE") from exc
            runtime = None if selected is None else load_s8_runtime_scenario(
                manifest_path=self.manager.manifest_path,
                materialization_index_path=self.manager.materialization_index_path,
                scenario_instance_id=selected, require_contact_system=True)
            self._rng, self._remaining, self.current, self.draw_index = rng, list(remaining), runtime, count
            self._schedule_stage = stage
            return
        expected_schema = ("approved-pool-frontal-boost-v2" if self._blockage_ids and self._other_ids
                           else "approved-pool-shuffle-v1")
        if not isinstance(state, dict) or state.get("schema_version") != expected_schema:
            raise S8RuntimeScenarioError("INVALID_POOL_SAMPLER_CHECKPOINT_SCHEMA")
        if (state.get("catalog_hash") != self.manager.catalog_hash
                or state.get("materialization_index_sha256") != self._materialization_index_sha256
                or type(state.get("seed")) is not int or state["seed"] != self.seed):
            raise S8RuntimeScenarioError("POOL_SAMPLER_CHECKPOINT_ASSETS_OR_SEED_MISMATCH")
        count = state.get("draw_index")
        if type(count) is not int or count < 0:
            raise S8RuntimeScenarioError("INVALID_POOL_SAMPLER_DRAW_INDEX")
        rng = random.Random(self.seed)
        remaining: list[str] = []
        last: str | None = None
        for _ in range(count):
            if not remaining:
                remaining = self._new_pass(rng, last)
            last = remaining.pop()
        if state.get("current_scenario_instance_id") != last:
            raise S8RuntimeScenarioError("POOL_SAMPLER_CHECKPOINT_IDENTITY_MISMATCH")
        current = None if last is None else load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=last,
            require_contact_system=True,
        )
        self._rng, self._remaining, self.current, self.draw_index = rng, remaining, current, count

    def restore_recorded_selection(self, selection: dict[str, Any]) -> None:
        """Recover an older checkpoint from its last activated scene receipt."""
        if self.obstacle_schedule_enabled:
            raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_REQUIRES_FULL_CHECKPOINT_STATE")
        if not isinstance(selection, dict) or selection.get("partition") != "TRAIN_POOL":
            raise S8RuntimeScenarioError("INVALID_LEGACY_POOL_SELECTION")
        state = self.checkpoint_state()
        state.update({
            "catalog_hash": selection.get("catalog_hash"),
            "seed": selection.get("selection_seed"),
            "draw_index": selection.get("draw_index"),
            "current_scenario_instance_id": selection.get("scenario_instance_id"),
        })
        # Validate the recorded world before committing the reconstructed state.
        selected_id = state["current_scenario_instance_id"]
        if not isinstance(selected_id, str) or selected_id not in self.ids:
            raise S8RuntimeScenarioError("INVALID_LEGACY_POOL_SELECTION_ID")
        runtime = load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=selected_id,
            require_contact_system=True,
        )
        if (selection.get("configuration_hash") != runtime.configuration_hash
                or selection.get("world_sha256") != runtime.world_sha256):
            raise S8RuntimeScenarioError("LEGACY_POOL_SELECTION_ASSET_MISMATCH")
        self.restore_checkpoint_state(state)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({self.manager.record(i)["primary_family"] for i in self.ids}))

    @property
    def maximum_curriculum_level(self) -> int:
        return 0

    def sample_training(self, *, max_curriculum_level: int | None = None,
                        environment_steps: int | None = None) -> ScenarioSpec:
        if max_curriculum_level is not None:
            raise S8RuntimeScenarioError("APPROVED_POOL_HAS_NO_VALIDATED_DIFFICULTY_MAPPING")
        eligible = None
        if self.obstacle_schedule_enabled:
            stage = self.obstacle_schedule_stage(environment_steps)
            if self._schedule_stage is not None and stage < self._schedule_stage:
                raise S8RuntimeScenarioError("OBSTACLE_SCHEDULE_CANNOT_MOVE_BACKWARDS")
            if self._schedule_stage != stage:
                self._remaining = []
                self._schedule_stage = stage
            eligible = self.scheduled_ids(environment_steps)
        if not self._remaining:
            self._remaining = self._new_pass(
                self._rng, None if self.current is None else self.current.scenario_instance_id, eligible)
        selected = self._remaining[-1]
        runtime = load_s8_runtime_scenario(
            manifest_path=self.manager.manifest_path,
            materialization_index_path=self.manager.materialization_index_path,
            scenario_instance_id=selected, require_contact_system=True)
        self._remaining.pop()
        self.current = runtime
        self.draw_index += 1
        return runtime.spec


def pool_environment_signature(runtime: S8RuntimeScenario) -> bytes:
    """Invariant world content for safe in-place obstacle replacement.

    Pool switching keeps the launch world's systems loaded and imports only
    obstacle models from the selected materialization. Thus plugin ordering
    in a source materialization is not part of the replacement environment;
    plugin definitions and their positions relative to non-plugin world
    elements remain part of the signature. Contact-before-Sensors is checked
    separately for every candidate world before it can enter this path.
    """
    world = ET.parse(runtime.world_path).getroot().find("world")
    names = {o.name for o in runtime.spec.obstacles}
    for item in list(world):
        if item.tag == "model" and item.get("name") in names:
            world.remove(item)
        elif ((item.tag == "model" and item.get("name") == "goal_marker")
              or (item.tag == "include" and item.findtext("name") == "qbot2e")):
            item.find("pose").text = "0 0 0 0 0 0"

    children = list(world)
    plugins = iter(sorted((item for item in children if item.tag == "plugin"),
                          key=lambda item: item.get("name", "")))
    world[:] = [next(plugins) if item.tag == "plugin" else item for item in children]
    return ET.tostring(world)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_contact_system_before_sensors(world_path: Path) -> None:
    """Reject worlds whose contact sensors cannot be initialized reliably."""
    try:
        root = ET.parse(world_path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise S8RuntimeScenarioError("WORLD_SDF_UNREADABLE") from exc
    plugin_names = [plugin.get("name", "") for plugin in root.iter("plugin")]
    if CONTACT_SYSTEM_NAME not in plugin_names:
        raise S8RuntimeScenarioError("CONTACT_SYSTEM_MISSING")
    if SENSORS_SYSTEM_NAME not in plugin_names:
        raise S8RuntimeScenarioError("SENSORS_SYSTEM_MISSING")
    if plugin_names.index(CONTACT_SYSTEM_NAME) > plugin_names.index(SENSORS_SYSTEM_NAME):
        raise S8RuntimeScenarioError("CONTACT_SYSTEM_MUST_PRECEDE_SENSORS")


def _nonempty_string(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise S8RuntimeScenarioError(f"S8 row lacks {field}")
    return value


def _footprint(obstacle: dict[str, Any]) -> tuple[BoxFootprint, ...]:
    components = obstacle.get("components")
    if components:
        boxes: list[BoxFootprint] = []
        for component in components:
            if component.get("type") != "box":
                raise S8RuntimeScenarioError("only approved box components are supported")
            pose = component.get("local_pose")
            size = component.get("size_xyz")
            if not isinstance(pose, list) or len(pose) != 6 or not isinstance(size, list) or len(size) != 3:
                raise S8RuntimeScenarioError("invalid S8 compound component")
            # The approved schema has two representations in the frozen
            # catalog: L components carry yaw in local_pose[5], while V
            # components carry it in local_yaw_deg.  The materializer gives
            # local_yaw_deg precedence, so the runtime adapter must do the
            # same or its collision footprint differs from the Gazebo model.
            yaw_degrees = component.get("local_yaw_deg", pose[5])
            boxes.append(BoxFootprint(float(pose[0]), float(pose[1]), math.radians(float(yaw_degrees)),
                                      float(size[0]), float(size[1])))
        return tuple(boxes)
    dimensions = obstacle.get("dimensions_m")
    if not isinstance(dimensions, list) or len(dimensions) != 3:
        raise S8RuntimeScenarioError("S8 obstacle lacks dimensions/components")
    return (BoxFootprint(0.0, 0.0, 0.0, float(dimensions[0]), float(dimensions[1])),)


def load_s8_runtime_scenario(*, manifest_path: Path, materialization_index_path: Path,
                             scenario_instance_id: str, expected_world_path: Path | None = None,
                             require_train_pool: bool = True,
                             require_contact_system: bool = False) -> S8RuntimeScenario:
    manifest_path = manifest_path.expanduser().resolve()
    materialization_index_path = materialization_index_path.expanduser().resolve()
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    matches = [row for row in rows if row.get("scenario_instance_id") == scenario_instance_id]
    if len(matches) != 1:
        raise S8RuntimeScenarioError(f"expected exactly one S8 scenario: {scenario_instance_id}")
    row = matches[0]
    if row.get("approval_state") != "APPROVED" or row.get("reviewer_status") != "APPROVED":
        raise S8RuntimeScenarioError("S8 scenario is not approved")
    if row.get("live_feasibility_status") != "GAZEBO_CERTIFIED":
        raise S8RuntimeScenarioError("S8 scenario is not Gazebo certified")
    if require_train_pool and row.get("partition") != "TRAIN_POOL":
        raise S8RuntimeScenarioError("fixed training mode requires TRAIN_POOL partition")

    index = json.loads(materialization_index_path.read_text(encoding="utf-8"))
    entries = [entry for entry in index.get("entries", []) if entry.get("scenario_instance_id") == scenario_instance_id]
    if len(entries) != 1:
        raise S8RuntimeScenarioError("S8 scenario has no unique materialization")
    entry = entries[0]
    configuration_hash = _nonempty_string(row, "configuration_hash")
    if entry.get("configuration_hash") != configuration_hash or entry.get("status") != "GAZEBO_CERTIFIED":
        raise S8RuntimeScenarioError("S8 materialization identity/status mismatch")
    world_path = (Path(entry["manifest_path"]).expanduser().resolve().parent / "world.sdf").resolve()
    if expected_world_path is not None and world_path != expected_world_path.expanduser().resolve():
        raise S8RuntimeScenarioError("launch world differs from selected S8 world")
    if not world_path.is_file() or _sha256(world_path) != entry.get("generated_world_sha256"):
        raise S8RuntimeScenarioError("selected S8 world hash mismatch")
    if require_contact_system:
        require_contact_system_before_sensors(world_path)
    dynamic_motion = None
    if row.get("dynamic_motion") is not None:
        # Preserve the existing expert motion contract and its certified-world
        # provenance when the same scene is selected for training.
        from dynamic_obstacle_evidence import validate_dynamic_scene
        dynamic_motion = validate_dynamic_scene(row, entry, world_path)

    obstacles: list[ObstaclePose] = []
    for obstacle in row.get("obstacles", []):
        pose = obstacle.get("pose", {})
        obstacles.append(ObstaclePose(
            name=_nonempty_string(obstacle, "object_id"),
            x=float(pose["x_m"]), y=float(pose["y_m"]), yaw=float(pose["yaw_rad"]),
            footprint=_footprint(obstacle),
        ))
    if not obstacles:
        raise S8RuntimeScenarioError("S8 scenario has no obstacles")
    start = row.get("start", {})
    goal = row.get("goal", {})
    source_id = _nonempty_string(row, "source_scenario_id")
    spec = ScenarioSpec(
        scenario_id=source_id,
        category=_nonempty_string(row, "primary_family"),
        split="train" if row.get("partition") == "TRAIN_POOL" else "eval",
        goal_x=float(goal["x"]), goal_y=float(goal["y"]),
        obstacles=tuple(obstacles), initial_yaw=float(start["yaw"]),
        variant="+".join(row.get("geometry_variants", [])) or "S8",
        curriculum_level=0, start_x=float(start["x"]), start_y=float(start["y"]),
    )
    return S8RuntimeScenario(
        spec=spec, scenario_instance_id=scenario_instance_id, source_scenario_id=source_id,
        configuration_hash=configuration_hash, catalog_sha256=_sha256(manifest_path),
        world_path=str(world_path), world_sha256=_sha256(world_path),
        materialization_manifest_path=str(Path(entry["manifest_path"]).expanduser().resolve()),
        dynamic_motion=dynamic_motion,
    )
