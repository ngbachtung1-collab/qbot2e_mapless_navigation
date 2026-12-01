#!/usr/bin/env python3
"""Export the trained simulation_09 TLD3 actor to ONNX.

The exported graph accepts a complete observation history and returns only the
normalized action. Conversion to physical linear/angular velocity remains the
responsibility of the deployment runtime.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import yaml

from core import project_root
from core.networks import TLD3Actor


PACKAGE_ROOT = project_root(__file__)
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
DEFAULT_CHECKPOINT = (
    Path.home()
    / ".ros"
    / "qbot2e_tld3"
    / "simulation_09"
    / "simulation_09_latest.pt"
)
DEFAULT_TRAINING_CONFIG = PACKAGE_ROOT / "params" / "qbot2e_sim09_training.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "deployment" / "onnx" / "qbot_tld3_actor.onnx"

EXPECTED_HISTORY_LENGTH = 9
EXPECTED_OBSERVATION_DIM = 22
EXPECTED_ACTION_DIM = 2


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--training-config", type=Path, default=DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _load_velocity_limits(path: Path) -> tuple[float, float]:
    with path.expanduser().open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    try:
        parameters = document["qbot_tld3_trainer"]["ros__parameters"]
        maximum_linear_speed_mps = float(parameters["maximum_linear_speed_mps"])
        maximum_angular_speed_radps = float(parameters["maximum_angular_speed_radps"])
        history_length = int(parameters["history_length"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid simulation_09 training config: {path}") from error

    if history_length != EXPECTED_HISTORY_LENGTH:
        raise ValueError(
            f"training config history_length={history_length}, "
            f"expected {EXPECTED_HISTORY_LENGTH}"
        )
    return maximum_linear_speed_mps, maximum_angular_speed_radps


def _load_actor(
    checkpoint_path: Path,
    maximum_linear_speed_mps: float,
    maximum_angular_speed_radps: float,
) -> TLD3Actor:
    checkpoint: Any = torch.load(
        checkpoint_path.expanduser(), map_location="cpu", weights_only=False
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint payload must be a dictionary")
    if "actor" not in checkpoint:
        raise KeyError("checkpoint does not contain the 'actor' state")

    dimensions = checkpoint.get("network_dimensions", {})
    observation_dim = int(dimensions.get("observation_dim", EXPECTED_OBSERVATION_DIM))
    history_length = int(dimensions.get("history_length", EXPECTED_HISTORY_LENGTH))
    lstm_hidden_dim = int(dimensions.get("lstm_hidden_dim", 128))
    actor_hidden_dim = int(dimensions.get("actor_hidden_dim", 256))
    action_dim = int(dimensions.get("action_dim", EXPECTED_ACTION_DIM))
    if (
        observation_dim != EXPECTED_OBSERVATION_DIM
        or history_length != EXPECTED_HISTORY_LENGTH
        or action_dim != EXPECTED_ACTION_DIM
    ):
        raise ValueError(
            "checkpoint dimensions do not match the deployment interface: "
            f"observation={observation_dim}, history={history_length}, "
            f"action={action_dim}"
        )

    checkpoint_config = checkpoint.get("config", {})
    checkpoint_v_max = float(
        checkpoint_config.get("maximum_linear_speed_mps", maximum_linear_speed_mps)
    )
    checkpoint_w_max = float(
        checkpoint_config.get("maximum_angular_speed_radps", maximum_angular_speed_radps)
    )
    if checkpoint_v_max != maximum_linear_speed_mps or checkpoint_w_max != maximum_angular_speed_radps:
        raise ValueError(
            "checkpoint and training YAML velocity limits differ: "
            f"checkpoint=({checkpoint_v_max}, {checkpoint_w_max}), "
            f"YAML=({maximum_linear_speed_mps}, {maximum_angular_speed_radps})"
        )

    actor = TLD3Actor(
        observation_dim=observation_dim,
        lstm_hidden_dim=lstm_hidden_dim,
        hidden_dim=actor_hidden_dim,
        maximum_linear_speed_mps=maximum_linear_speed_mps,
        maximum_angular_speed_radps=maximum_angular_speed_radps,
    )
    # Intentionally load only the online actor. No target network, critic,
    # replay buffer, or optimizer state participates in this export.
    actor.load_state_dict(checkpoint["actor"], strict=True)
    actor.eval()
    return actor


def export_actor(
    checkpoint_path: Path,
    training_config_path: Path,
    output_path: Path,
) -> Path:
    maximum_linear_speed_mps, maximum_angular_speed_radps = _load_velocity_limits(
        training_config_path
    )
    actor = _load_actor(
        checkpoint_path,
        maximum_linear_speed_mps,
        maximum_angular_speed_radps,
    )

    observation_sequence = torch.zeros(
        (1, EXPECTED_HISTORY_LENGTH, EXPECTED_OBSERVATION_DIM), dtype=torch.float32
    )
    with torch.inference_mode():
        normalized_action = actor(observation_sequence)
    if tuple(normalized_action.shape) != (1, EXPECTED_ACTION_DIM):
        raise RuntimeError(
            f"actor returned {tuple(normalized_action.shape)}, expected (1, 2)"
        )

    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            actor,
            (observation_sequence,),
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=["observation_sequence"],
            output_names=["normalized_action"],
            dynamo=False,
        )

    print(f"Exported actor: {output_path}")
    print("Input:  observation_sequence float32 [1, 9, 22]")
    print("Output: normalized_action float32 [1, 2]")
    print(
        "Runtime scaling (outside ONNX): "
        f"linear.x = action[0] * {maximum_linear_speed_mps}, "
        f"angular.z = action[1] * {maximum_angular_speed_radps}"
    )
    return output_path


def main() -> None:
    arguments = _arguments()
    export_actor(arguments.checkpoint, arguments.training_config, arguments.output)


if __name__ == "__main__":
    main()
