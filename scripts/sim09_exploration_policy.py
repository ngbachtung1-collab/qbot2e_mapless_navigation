"""Goal-independent random Sim09 exploration policy."""

from __future__ import annotations

import random
from dataclasses import dataclass


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class ExplorationAction:
    normalized: tuple[float, float]
    draw_index: int


class HeldRandomExplorationPolicy:
    """Sample independent bounded controls; goal observations do not steer it."""

    def __init__(self, *, seed: int, minimum_linear_normalized: float,
                 action_hold_steps: int = 5) -> None:
        if not 0.0 <= minimum_linear_normalized <= 1.0:
            raise ValueError("minimum_linear_normalized must lie in [0,1]")
        if action_hold_steps <= 0:
            raise ValueError("action_hold_steps must be positive")
        self._rng = random.Random(int(seed))
        self._minimum = float(minimum_linear_normalized)
        self._hold_steps = int(action_hold_steps)
        self._held: ExplorationAction | None = None
        self._remaining = 0
        self._next_draw_index = 0

    def choose(self, goal_angle_normalized: float) -> ExplorationAction:
        if self._held is None or self._remaining <= 0:
            v_norm = self._rng.uniform(self._minimum, 1.0)
            # Keep the goal angle in the message contract for provenance, but
            # do not use it to bias exploration toward the goal.
            _ = goal_angle_normalized
            omega_norm = self._rng.uniform(-1.0, 1.0)
            self._held = ExplorationAction(
                normalized=(v_norm, omega_norm),
                draw_index=self._next_draw_index)
            self._next_draw_index += 1
            self._remaining = self._hold_steps
        self._remaining -= 1
        return self._held

    def reset_hold(self) -> None:
        """End the current held command without rewinding the RNG stream."""
        self._held = None
        self._remaining = 0
