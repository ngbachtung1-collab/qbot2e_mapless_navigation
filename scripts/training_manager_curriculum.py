"""Declarative, fail-closed scenario curriculum control for TM6."""

from __future__ import annotations

import random
from typing import Any

from training_manager_scenario import ScenarioManager


class CurriculumError(ValueError):
    pass


class CurriculumManager:
    def __init__(self, scenario_manager: ScenarioManager, stages: list[dict[str, Any]]) -> None:
        if not stages:
            raise CurriculumError("curriculum must declare at least one stage")
        self.scenario_manager = scenario_manager
        self._stages: dict[str, dict[str, Any]] = {}
        for stage in stages:
            stage_id = stage.get("stage_id")
            if not isinstance(stage_id, str) or not stage_id or stage_id in self._stages:
                raise CurriculumError("stage_id must be unique nonempty string")
            ids = stage.get("allowed_scenario_ids")
            if not isinstance(ids, list) or not ids or not all(isinstance(item, str) for item in ids):
                raise CurriculumError(f"{stage_id}: allowed_scenario_ids must be a nonempty explicit list")
            for scenario_id in ids:
                if self.scenario_manager.record(scenario_id)["partition"] != "TRAIN_POOL":
                    raise CurriculumError(f"{stage_id}: heldout/nontrain scenario is forbidden: {scenario_id}")
            if not isinstance(stage.get("fixed_random_seed"), int):
                raise CurriculumError(f"{stage_id}: fixed_random_seed is required")
            if not isinstance(stage.get("source_sampler_config_id"), str) or not stage["source_sampler_config_id"]:
                raise CurriculumError(f"{stage_id}: source_sampler_config_id is required")
            self._stages[stage_id] = dict(stage)

    def select_world(self, stage_id: str, episode_index: int) -> dict[str, Any]:
        stage = self._stage(stage_id)
        if not isinstance(episode_index, int) or episode_index < 0:
            raise CurriculumError("episode_index must be nonnegative integer")
        ids = sorted(stage["allowed_scenario_ids"])
        selected = random.Random(stage["fixed_random_seed"] + episode_index).choice(ids)
        row = self.scenario_manager.record(selected)
        return {"stage_id": stage_id, "episode_index": episode_index, "scenario_instance_id": selected, "partition": row["partition"], "catalog_hash": self.scenario_manager.catalog_hash}

    def advancement(self, stage_id: str, evaluation: dict[str, Any] | None) -> dict[str, str]:
        stage = self._stage(stage_id)
        rule = stage.get("progression_rule")
        if not isinstance(rule, dict) or rule.get("threshold_values") in {None, "UNSET"}:
            return {"status": "BLOCKED_STAGE_GATE", "reason": "threshold_values are not owner-approved"}
        if evaluation is None or evaluation.get("protocol_id") != rule.get("metric_protocol_id"):
            return {"status": "BLOCKED_STAGE_GATE", "reason": "required evaluation protocol evidence unavailable"}
        # Metrics are deliberately not interpreted here until their definitions
        # are supplied in the immutable stage configuration.
        return {"status": "BLOCKED_STAGE_GATE", "reason": "metric comparator requires declared metric definitions"}

    def _stage(self, stage_id: str) -> dict[str, Any]:
        try:
            return self._stages[stage_id]
        except KeyError as exc:
            raise CurriculumError(f"unknown stage: {stage_id}") from exc
