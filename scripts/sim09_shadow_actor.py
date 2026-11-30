#!/usr/bin/env python3
"""Read-only native-PyTorch H9 actor adapter for Sim09 inspection.

This adapter is intentionally not a controller.  It loads only a trained
checkpoint actor and converts its normalized proposal to the existing Sim09
action units.  If the checkpoint was trained with a narrower angular range,
that range is retained as an explicit actor saturation instead of amplifying
the turn command to Sim09's broader interface limit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from sim09_checkpoint_compatibility import inspect_checkpoint
from tld3_networks import OBSERVATION_DIM, TLD3Actor


class Sim09ShadowActor:
    """Frozen H9 actor proposal adapter; it never publishes a command."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        history_length: int = 9,
        maximum_linear_speed_mps: float = 0.50,
        maximum_angular_speed_radps: float = 1.57,
    ) -> None:
        self.report = inspect_checkpoint(
            checkpoint,
            expected_history_length=history_length,
            expected_linear_speed_mps=maximum_linear_speed_mps,
            expected_angular_speed_radps=maximum_angular_speed_radps,
            require_trained=True,
            allow_actor_angular_saturation=True,
        )
        if not self.report["compatible"]:
            raise ValueError(
                "checkpoint is not a usable frozen Sim09 H9 actor: "
                + ", ".join(self.report["blockers"])
            )
        architecture = self.report["architecture"]
        hidden_dim = 256 if architecture == "CURRENT_256" else 128
        payload = torch.load(Path(checkpoint).expanduser().resolve(), map_location="cpu", weights_only=True)
        actor = TLD3Actor(
            hidden_dim=hidden_dim,
            maximum_linear_speed_mps=maximum_linear_speed_mps,
            maximum_angular_speed_radps=maximum_angular_speed_radps,
        )
        actor.load_state_dict(payload["actor"])
        actor.eval()
        self._actor = actor
        self._history_length = int(history_length)
        self._v_max = float(maximum_linear_speed_mps)
        self._w_max = float(maximum_angular_speed_radps)
        self._angular_cap = float(self.report["actor_angular_saturation"]["normalized_sim09_cap"] or 1.0)

    @property
    def history_length(self) -> int:
        return self._history_length

    def propose(self, history: np.ndarray) -> dict[str, Any]:
        sequence = np.asarray(history, dtype=np.float32)
        expected = (self._history_length, OBSERVATION_DIM)
        if sequence.shape != expected:
            raise ValueError(f"expected H9 history shape {expected}, got {sequence.shape}")
        if not np.isfinite(sequence).all():
            raise ValueError("history contains NaN or infinity")
        with torch.no_grad():
            raw = self._actor(torch.from_numpy(sequence).unsqueeze(0))[0].numpy()
        normalized = raw.astype(np.float32, copy=True)
        normalized[0] = np.clip(normalized[0], 0.0, 1.0)
        normalized[1] = np.clip(normalized[1] * self._angular_cap, -self._angular_cap, self._angular_cap)
        physical = np.array(
            [normalized[0] * self._v_max, normalized[1] * self._w_max], dtype=np.float32
        )
        return {
            "actor_output_status": "SHADOW_FROZEN_ACTOR",
            "actor_checkpoint_id": self.report["checkpoint_sha256"],
            "model_history_length": self._history_length,
            "raw_checkpoint_normalized_action": raw.astype(np.float32).tolist(),
            "sim09_normalized_action": normalized.tolist(),
            "sim09_physical_action": physical.tolist(),
            "actor_angular_saturation": self.report["actor_angular_saturation"],
        }
