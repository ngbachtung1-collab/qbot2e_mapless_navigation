#!/usr/bin/env python3
"""Offline shape, range, gradient, and checkpoint test for TLD3 networks."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tld3_networks import (
    ACTION_DIM,
    NetworkDimensions,
    OBSERVATION_DIM,
    TLD3Actor,
    TwinCritic,
    count_trainable_parameters,
)


def finite_gradients(module: nn.Module) -> bool:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.grad is not None
    ]
    return bool(gradients) and all(
        torch.isfinite(gradient).all().item() for gradient in gradients
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--history-length", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.history_length <= 0:
        raise SystemExit("--history-length must be positive")

    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False")

    actor = TLD3Actor().to(device)
    critics = TwinCritic().to(device)
    dimensions = NetworkDimensions(history_length=args.history_length)
    assert actor.lstm.hidden_size == 128
    assert actor.fc1.out_features == dimensions.actor_hidden_dim == 256
    assert actor.fc2.out_features == 256
    assert critics.q1.state_layer.out_features == dimensions.critic_state_hidden_dim == 512
    assert critics.q1.joint_layer1.out_features == dimensions.critic_joint_hidden_dim == 512
    assert critics.q1.joint_layer2.in_features == 512
    assert critics.q1.joint_layer2.out_features == 512

    # Synthetic normalized observations. Depth and goal-distance channels are
    # non-negative; signed angle / velocity channels remain in [-1, 1].
    sequence = torch.rand(
        args.batch_size,
        args.history_length,
        OBSERVATION_DIM,
        device=device,
    )
    sequence[..., 19:22] = sequence[..., 19:22] * 2.0 - 1.0

    normalized_action = actor(sequence)
    physical_action = actor.to_physical(normalized_action)
    current_observation = sequence[:, -1, :]
    q1, q2 = critics(current_observation, normalized_action)

    assert normalized_action.shape == (args.batch_size, ACTION_DIM)
    assert physical_action.shape == (args.batch_size, ACTION_DIM)
    assert q1.shape == (args.batch_size, 1)
    assert q2.shape == (args.batch_size, 1)
    assert torch.isfinite(normalized_action).all()
    assert torch.isfinite(physical_action).all()
    assert torch.isfinite(q1).all() and torch.isfinite(q2).all()
    assert torch.all((0.0 <= normalized_action[:, 0]) & (normalized_action[:, 0] <= 1.0))
    assert torch.all((-1.0 <= normalized_action[:, 1]) & (normalized_action[:, 1] <= 1.0))
    assert torch.all((0.0 <= physical_action[:, 0]) & (physical_action[:, 0] <= 0.50))
    assert torch.all((-1.57 <= physical_action[:, 1]) & (physical_action[:, 1] <= 1.57))

    # Critic gradient test using a synthetic numerical target.
    target_q = torch.zeros_like(q1)
    critic_loss = nn.functional.mse_loss(q1, target_q)
    critic_loss = critic_loss + nn.functional.mse_loss(q2, target_q)
    critics.zero_grad(set_to_none=True)
    critic_loss.backward()
    assert finite_gradients(critics)

    # Actor gradient test through critic 1. Critic weights are temporarily
    # frozen so only the actor receives parameter gradients.
    for parameter in critics.parameters():
        parameter.requires_grad_(False)

    actor.zero_grad(set_to_none=True)
    predicted_action = actor(sequence)
    actor_loss = -critics.q1(current_observation, predicted_action).mean()
    actor_loss.backward()
    assert finite_gradients(actor)

    for parameter in critics.parameters():
        parameter.requires_grad_(True)

    if args.save_checkpoint is not None:
        args.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 1,
                "actor_state_dict": actor.state_dict(),
                "history_length": args.history_length,
                "observation_dim": OBSERVATION_DIM,
                "action_dim": ACTION_DIM,
                "maximum_linear_speed_mps": 0.50,
                "maximum_angular_speed_radps": 1.57,
                "note": "Untrained smoke-test checkpoint; never enable motion with it.",
            },
            args.save_checkpoint,
        )

    first_norm = normalized_action[0].detach().cpu().tolist()
    first_physical = physical_action[0].detach().cpu().tolist()

    print("[test][runtime][torch]", torch.__version__)
    print("[test][runtime][device]", device)
    print("[test][shape][sequence]", tuple(sequence.shape))
    print("[test][shape][normalized-action]", tuple(normalized_action.shape))
    print("[test][shape][q-values]", tuple(q1.shape), tuple(q2.shape))
    print(
        "[test][action][sample] "
        f"normalized=({first_norm[0]:.6f}, {first_norm[1]:.6f}), "
        f"physical=({first_physical[0]:.6f} m/s, "
        f"{first_physical[1]:.6f} rad/s)"
    )
    print("[test][parameters][actor]", count_trainable_parameters(actor))
    print("[test][parameters][twin-critics]", count_trainable_parameters(critics))
    print("[test][loss][critic]", f"{critic_loss.item():.8f}")
    print("[test][loss][actor]", f"{actor_loss.item():.8f}")
    print("[test][result][pass] all shape, range, finite-value, and gradient checks passed")


if __name__ == "__main__":
    main()
