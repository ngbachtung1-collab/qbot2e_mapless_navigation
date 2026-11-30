#!/usr/bin/env python3
"""Read-only, fail-closed compatibility audit for native PyTorch Sim09 checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch


LEGACY_ACTOR_SHAPES = {
    "lstm.weight_ih_l0": (512, 22),
    "lstm.weight_hh_l0": (512, 128),
    "fc1.weight": (128, 128),
    "fc2.weight": (128, 128),
    "output_layer.weight": (2, 128),
}
CURRENT_ACTOR_SHAPES = {
    "lstm.weight_ih_l0": (512, 22),
    "lstm.weight_hh_l0": (512, 128),
    "fc1.weight": (256, 128),
    "fc2.weight": (256, 256),
    "output_layer.weight": (2, 256),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _shape_map(state: Any) -> dict[str, tuple[int, ...]]:
    if not isinstance(state, dict):
        return {}
    return {
        str(name): tuple(value.shape)
        for name, value in state.items()
        if isinstance(value, torch.Tensor)
    }


def _matches(required: dict[str, tuple[int, ...]], actual: dict[str, tuple[int, ...]]) -> bool:
    return all(actual.get(name) == shape for name, shape in required.items())


def actor_angular_saturation_scale(
    checkpoint_angular_speed_radps: float,
    runtime_angular_speed_radps: float,
) -> float:
    """Return the normalized Sim09 cap that preserves a checkpoint's turn range.

    A legacy actor trained with (for example) +/-1.0 rad/s must not be silently
    amplified merely because Sim09 accepts +/-1.57 rad/s.  The caller keeps the
    Sim09 command interface, but scales and caps this actor's normalized turn
    proposal by ``checkpoint/runtime``.  Widening a checkpoint range is never
    allowed through this helper.
    """
    saved = float(checkpoint_angular_speed_radps)
    runtime = float(runtime_angular_speed_radps)
    if not math.isfinite(saved) or not math.isfinite(runtime) or saved <= 0.0 or runtime <= 0.0:
        raise ValueError("angular speed limits must be finite and positive")
    if saved > runtime + 1e-12:
        raise ValueError("checkpoint angular range exceeds the Sim09 runtime range")
    return min(1.0, saved / runtime)


def inspect_checkpoint(
    checkpoint: str | Path,
    *,
    expected_history_length: int = 9,
    expected_linear_speed_mps: float = 0.5,
    expected_angular_speed_radps: float = 1.57,
    require_trained: bool = True,
    allow_actor_angular_saturation: bool = False,
) -> dict[str, Any]:
    path = Path(checkpoint).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a dictionary")

    config = payload.get("config")
    if not isinstance(config, dict):
        config = {}
    actor_shapes = _shape_map(payload.get("actor"))
    actor_target_shapes = _shape_map(payload.get("actor_target"))
    critic_shapes = _shape_map(payload.get("critics"))
    critic_target_shapes = _shape_map(payload.get("critics_target"))

    architecture = "UNSUPPORTED"
    if _matches(CURRENT_ACTOR_SHAPES, actor_shapes) and _matches(CURRENT_ACTOR_SHAPES, actor_target_shapes):
        architecture = "CURRENT_256"
    elif _matches(LEGACY_ACTOR_SHAPES, actor_shapes) and _matches(LEGACY_ACTOR_SHAPES, actor_target_shapes):
        architecture = "SUPPORTED_LEGACY_128_MIGRATION"

    history = config.get("history_length")
    linear = config.get("maximum_linear_speed_mps")
    angular = config.get("maximum_angular_speed_radps")
    environment_steps = int(payload.get("environment_steps", 0))
    actor_updates = int(payload.get("actor_updates", 0))
    critic_updates = int(payload.get("critic_updates", 0))
    warmup = int(config.get("warmup_transitions", 0))

    angular_exact = isinstance(angular, (int, float)) and math.isclose(
        float(angular), expected_angular_speed_radps, rel_tol=0.0, abs_tol=1e-12
    )
    angular_saturation_scale: float | None = None
    if not angular_exact and allow_actor_angular_saturation and isinstance(angular, (int, float)):
        try:
            angular_saturation_scale = actor_angular_saturation_scale(
                float(angular), expected_angular_speed_radps
            )
        except ValueError:
            angular_saturation_scale = None
    angular_compatible = angular_exact or angular_saturation_scale is not None

    checks = {
        "format_v1": payload.get("format") == "qbot2e_tld3_checkpoint_v1",
        "history_h9": history == expected_history_length,
        "actor_architecture_supported": architecture != "UNSUPPORTED",
        "actor_and_target_present": bool(actor_shapes and actor_target_shapes),
        "critics_and_targets_present": bool(critic_shapes and critic_target_shapes),
        "trained_actor": (not require_trained)
        or (actor_updates > 0 and environment_steps > warmup),
        "trained_critics": (not require_trained) or critic_updates > 0,
        "linear_range_matches_runtime": isinstance(linear, (int, float))
        and math.isclose(float(linear), expected_linear_speed_mps, rel_tol=0.0, abs_tol=1e-12),
        "angular_range_matches_runtime": angular_exact,
        "angular_range_preserved_by_actor_saturation": angular_compatible,
    }
    compatible = all(value for name, value in checks.items()
                     if name != "angular_range_matches_runtime" or angular_exact or angular_saturation_scale is None)
    blockers = [
        name for name, passed in checks.items()
        if not passed and not (
            name == "angular_range_matches_runtime"
            and angular_saturation_scale is not None
        )
    ]
    return {
        "schema_version": "sim09-checkpoint-compatibility-1.0",
        "checkpoint_path": str(path),
        "checkpoint_sha256": _sha256(path),
        "checkpoint_size_bytes": path.stat().st_size,
        "status": (
            "COMPATIBLE"
            if compatible and angular_saturation_scale is None
            else "COMPATIBLE_WITH_ACTOR_ANGULAR_SATURATION"
            if compatible
            else "INCOMPATIBLE"
        ),
        "compatible": compatible,
        "architecture": architecture,
        "environment_steps": environment_steps,
        "actor_updates": actor_updates,
        "critic_updates": critic_updates,
        "checkpoint_contract": {
            "history_length": history,
            "maximum_linear_speed_mps": linear,
            "maximum_angular_speed_radps": angular,
        },
        "runtime_contract": {
            "history_length": expected_history_length,
            "maximum_linear_speed_mps": expected_linear_speed_mps,
            "maximum_angular_speed_radps": expected_angular_speed_radps,
        },
        "actor_angular_saturation": {
            "enabled": angular_saturation_scale is not None,
            "checkpoint_limit_radps": None if angular_saturation_scale is None else float(angular),
            "runtime_limit_radps": expected_angular_speed_radps,
            "normalized_sim09_cap": angular_saturation_scale,
        },
        "require_trained": require_trained,
        "checks": checks,
        "blockers": blockers,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--history-length", type=int, default=9)
    parser.add_argument("--linear-speed-mps", type=float, default=0.5)
    parser.add_argument("--angular-speed-radps", type=float, default=1.57)
    parser.add_argument("--allow-untrained", action="store_true")
    parser.add_argument(
        "--allow-actor-angular-saturation",
        action="store_true",
        help="preserve a narrower trained actor turn range inside the Sim09 range",
    )
    args = parser.parse_args()
    report = inspect_checkpoint(
        args.checkpoint,
        expected_history_length=args.history_length,
        expected_linear_speed_mps=args.linear_speed_mps,
        expected_angular_speed_radps=args.angular_speed_radps,
        require_trained=not args.allow_untrained,
        allow_actor_angular_saturation=args.allow_actor_angular_saturation,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["compatible"] else 2)


if __name__ == "__main__":
    main()
