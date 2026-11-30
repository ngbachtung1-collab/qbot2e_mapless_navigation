"""One-authority handoff from Scenario Handler setup to Episode Handler start.

The coordinator has no Gazebo calls of its own.  Its sole world-changing path
is ``ScenarioHandler.prepare``; an Episode Handler is given only the resulting
verified token.  A ROS-facing session owner can wrap this small in-process
adapter once its launch/reset binding is available.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from episode_handler_runtime import EpisodeHandler, EpisodeState
from scenario_handler_runtime import ScenarioHandler, ScenarioRequest


class HandlerSessionError(RuntimeError):
    pass


class HandlerSessionCoordinator:
    """Start at most one episode using exactly one Scenario Handler request."""

    def __init__(self, *, scenario_handler: ScenarioHandler, episode_handler: EpisodeHandler) -> None:
        self.scenario_handler = scenario_handler
        self.episode_handler = episode_handler
        self._request_id: str | None = None

    @staticmethod
    def _validate_authority(request: ScenarioRequest, controller_source: str) -> None:
        # A broad train/read-only grouping is insufficient: accepting an
        # ONLINE_TRAINING controller for an EXPERT request would destroy the
        # provenance required for replay and inspection. PILOT is explicitly
        # non-collecting even though it may use a TRAIN_POOL scene.
        expected = {
            "EXPERT": "EXPERT",
            "FREE_EXPLORE": "FREE_EXPLORE",
            "ONLINE_TRAINING": "ONLINE_TRAINING",
            "BOOTSTRAP": "ONLINE_TRAINING",
            "PILOT": "PILOT",
            "EVAL": "INFERENCE",
            "INFERENCE": "INFERENCE",
            "FREE_ROAMING": "FREE_ROAMING",
        }.get(request.purpose)
        if expected is None or controller_source != expected:
            raise HandlerSessionError(f"PURPOSE_CONTROLLER_MISMATCH:{request.purpose}:{controller_source}")

    def start(self, request: ScenarioRequest, *, controller_source: str,
              run_id: str | None = None) -> dict[str, Any]:
        """Prepare the scene once, then arm EH; no movement starts here."""
        self._validate_authority(request, controller_source)
        if self.episode_handler.state is not EpisodeState.IDLE:
            if self._request_id == request.request_id:
                ready = self.episode_handler.ready
                if ready is None:
                    raise HandlerSessionError("ACTIVE_SESSION_HAS_NO_READY_TOKEN")
                return {"status": "ALREADY_ARMED", "scenario_ready": asdict(ready)}
            raise HandlerSessionError("SESSION_ALREADY_ACTIVE")
        ready = self.scenario_handler.prepare(request)
        # If accepting the token fails, it was never an episode start; callers
        # can persist/diagnose the Scenario Handler result without fabricating
        # an EpisodeEnd record.
        self.episode_handler.accept_ready(ready, controller_source, run_id)
        self._request_id = request.request_id
        return {"status": "WAIT_FRESH_OBSERVATION", "scenario_ready": asdict(ready)}

    def status(self) -> dict[str, Any]:
        ready = self.episode_handler.ready
        return {"request_id": self._request_id, "episode_state": self.episode_handler.state.value,
                "scenario_ready": None if ready is None else asdict(ready)}

    def abort(self, reason: str) -> dict[str, Any]:
        if self.episode_handler.state is EpisodeState.IDLE:
            raise HandlerSessionError("NO_ACTIVE_SESSION")
        return self.episode_handler.abort(reason)
