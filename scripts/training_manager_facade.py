"""One umbrella facade for Scenario, Exploration, Training, Evaluation and Experiment managers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from training_manager_curriculum import CurriculumManager
from training_manager_experiment import ExperimentRegistry
from training_manager_exploration import ExpertEligibilityGate
from training_manager_replay import SourceAwareReplay
from training_manager_scenario import ScenarioManager


@dataclass
class TrainingManagerFacade:
    """Composition root only; no facade calls another manager implicitly."""

    scenario_manager: ScenarioManager
    exploration_manager: ExpertEligibilityGate
    training_replay: SourceAwareReplay | None
    curriculum_manager: CurriculumManager | None
    experiment_manager: ExperimentRegistry

    @classmethod
    def from_paths(cls, *, scenario_manifest: Path, materialization_index: Path,
                   experiment_registry_root: Path, replay_entries: list[dict[str, Any]] | None = None,
                   replay_snapshot_id: str | None = None, curriculum_stages: list[dict[str, Any]] | None = None) -> "TrainingManagerFacade":
        scenarios = ScenarioManager(scenario_manifest, materialization_index)
        replay = None
        if replay_entries is not None:
            if not replay_snapshot_id:
                raise ValueError("replay_snapshot_id is required with replay entries")
            replay = SourceAwareReplay(replay_entries, replay_snapshot_id)
        curriculum = CurriculumManager(scenarios, curriculum_stages) if curriculum_stages else None
        return cls(scenarios, ExpertEligibilityGate(), replay, curriculum, ExperimentRegistry(experiment_registry_root))

    def readiness(self) -> dict[str, str]:
        return {
            "ScenarioManager": "READY_IMMUTABLE_CATALOG",
            "ExplorationManager": "SYNTHETIC_GATE_READY_LIVE_INPUT_BLOCKED",
            "TrainingManager": "READY_SOURCE_ADAPTER" if self.training_replay else "BLOCKED_FROZEN_BANKS_UNAVAILABLE",
            "EvaluationManager": "SYNTHETIC_FIREWALL_READY_CHECKPOINT_REQUIRED",
            "ExperimentManager": "READY_EMPTY_REGISTRY",
        }
