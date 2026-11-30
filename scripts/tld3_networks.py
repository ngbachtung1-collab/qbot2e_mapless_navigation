"""PyTorch networks for the project's TLD3 baseline.

The actor receives a contiguous observation sequence with shape
``[batch, history, 22]``. It returns a normalized action:

- action[..., 0]: normalized forward speed in ``[0, 1]``;
- action[..., 1]: normalized angular speed in ``[-1, 1]``.

Conversion to physical units is explicit and is performed exactly once through
:meth:`TLD3Actor.to_physical`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor, nn


OBSERVATION_DIM: Final[int] = 22
ACTION_DIM: Final[int] = 2


@dataclass(frozen=True)
class NetworkDimensions:
    """Fixed dimensions of the project baseline."""

    observation_dim: int = OBSERVATION_DIM
    history_length: int = 6
    lstm_hidden_dim: int = 128
    actor_hidden_dim: int = 256
    critic_state_hidden_dim: int = 512
    critic_joint_hidden_dim: int = 512
    action_dim: int = ACTION_DIM


class TLD3Actor(nn.Module):
    """LSTM actor used by the project baseline.

    Architecture
    ------------
    ``[B, H, 22] -> LSTM(128) -> FC(256) -> ReLU -> FC(256) ->``
    ``ReLU -> FC(2)``.

    The first output uses sigmoid because reverse motion is disabled. The
    second output uses tanh because left and right turns require a signed
    angular velocity.
    """

    def __init__(
        self,
        *,
        observation_dim: int = OBSERVATION_DIM,
        lstm_hidden_dim: int = 128,
        hidden_dim: int = 256,
        maximum_linear_speed_mps: float = 0.50,
        maximum_angular_speed_radps: float = 1.57,
    ) -> None:
        super().__init__()

        if observation_dim <= 0:
            raise ValueError("observation_dim must be positive")
        if lstm_hidden_dim <= 0 or hidden_dim <= 0:
            raise ValueError("hidden dimensions must be positive")
        if maximum_linear_speed_mps <= 0.0:
            raise ValueError("maximum_linear_speed_mps must be positive")
        if maximum_angular_speed_radps <= 0.0:
            raise ValueError("maximum_angular_speed_radps must be positive")

        self.observation_dim = int(observation_dim)
        self.maximum_linear_speed_mps = float(maximum_linear_speed_mps)
        self.maximum_angular_speed_radps = float(
            maximum_angular_speed_radps
        )

        self.lstm = nn.LSTM(
            input_size=self.observation_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.fc1 = nn.Linear(lstm_hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, ACTION_DIM)
        self.activation = nn.ReLU()

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Use conservative, reproducible output-layer initialization."""
        for name, parameter in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

        nn.init.kaiming_uniform_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc2.bias)

        # Keep an untrained actor near the middle of the normalized range. It is
        # still unsafe for motion; the runtime node refuses to command the robot
        # without a checkpoint.
        nn.init.uniform_(self.output_layer.weight, -3.0e-3, 3.0e-3)
        nn.init.zeros_(self.output_layer.bias)

    def _validate_sequence(self, observation_sequence: Tensor) -> None:
        if observation_sequence.ndim != 3:
            raise ValueError(
                "Actor input must have shape [batch, history, observation_dim]; "
                f"received {tuple(observation_sequence.shape)}"
            )
        if observation_sequence.shape[1] <= 0:
            raise ValueError("Actor history dimension must be non-zero")
        if observation_sequence.shape[2] != self.observation_dim:
            raise ValueError(
                f"Actor expected observation_dim={self.observation_dim}, "
                f"received {observation_sequence.shape[2]}"
            )
        if not torch.isfinite(observation_sequence).all():
            raise ValueError("Actor input contains NaN or infinity")

    def forward(self, observation_sequence: Tensor) -> Tensor:
        """Return normalized action ``[v_norm, omega_norm]``.

        ``v_norm`` is in ``[0, 1]`` and ``omega_norm`` is in ``[-1, 1]``.
        """
        self._validate_sequence(observation_sequence)

        recurrent_output, _ = self.lstm(observation_sequence)
        temporal_summary = recurrent_output[:, -1, :]

        hidden = self.activation(self.fc1(temporal_summary))
        hidden = self.activation(self.fc2(hidden))
        raw_action = self.output_layer(hidden)

        linear_normalized = torch.sigmoid(raw_action[:, 0:1])
        angular_normalized = torch.tanh(raw_action[:, 1:2])
        return torch.cat((linear_normalized, angular_normalized), dim=-1)

    def to_physical(self, normalized_action: Tensor) -> Tensor:
        """Convert normalized action to ``[m/s, rad/s]`` explicitly."""
        if normalized_action.ndim < 1 or normalized_action.shape[-1] != 2:
            raise ValueError(
                "normalized_action must have final dimension 2; "
                f"received {tuple(normalized_action.shape)}"
            )
        if not torch.isfinite(normalized_action).all():
            raise ValueError("normalized_action contains NaN or infinity")

        linear_mps = normalized_action[..., 0:1].clamp(0.0, 1.0)
        linear_mps = linear_mps * self.maximum_linear_speed_mps

        angular_radps = normalized_action[..., 1:2].clamp(-1.0, 1.0)
        angular_radps = angular_radps * self.maximum_angular_speed_radps

        return torch.cat((linear_mps, angular_radps), dim=-1)


class TLD3Critic(nn.Module):
    """One project-baseline critic using the current 22-D state and action.

    The actor sees an observation history. The baseline critic intentionally
    receives only the final current observation, matching the previously fixed
    project architecture. This asymmetry is retained for the minimum baseline
    and must be revisited if partial observability remains a practical issue.
    """

    def __init__(
        self,
        *,
        observation_dim: int = OBSERVATION_DIM,
        action_dim: int = ACTION_DIM,
        state_hidden_dim: int = 512,
        joint_hidden_dim: int = 512,
    ) -> None:
        super().__init__()

        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        if state_hidden_dim <= 0 or joint_hidden_dim <= 0:
            raise ValueError("critic hidden dimensions must be positive")

        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)

        self.state_layer = nn.Linear(observation_dim, state_hidden_dim)
        self.joint_layer1 = nn.Linear(
            state_hidden_dim + action_dim,
            joint_hidden_dim,
        )
        self.joint_layer2 = nn.Linear(
            joint_hidden_dim,
            joint_hidden_dim,
        )
        self.q_layer = nn.Linear(joint_hidden_dim, 1)
        self.activation = nn.ReLU()

        nn.init.kaiming_uniform_(
            self.state_layer.weight,
            nonlinearity="relu",
        )
        nn.init.zeros_(self.state_layer.bias)
        nn.init.kaiming_uniform_(
            self.joint_layer1.weight,
            nonlinearity="relu",
        )
        nn.init.zeros_(self.joint_layer1.bias)
        nn.init.kaiming_uniform_(
            self.joint_layer2.weight,
            nonlinearity="relu",
        )
        nn.init.zeros_(self.joint_layer2.bias)
        nn.init.uniform_(self.q_layer.weight, -3.0e-3, 3.0e-3)
        nn.init.zeros_(self.q_layer.bias)

    def forward(self, current_observation: Tensor, action: Tensor) -> Tensor:
        """Return one scalar Q estimate per state-action pair."""
        if current_observation.ndim != 2:
            raise ValueError(
                "Critic observation must have shape [batch, observation_dim]; "
                f"received {tuple(current_observation.shape)}"
            )
        if action.ndim != 2:
            raise ValueError(
                "Critic action must have shape [batch, action_dim]; "
                f"received {tuple(action.shape)}"
            )
        if current_observation.shape[0] != action.shape[0]:
            raise ValueError("Critic observation and action batch sizes differ")
        if current_observation.shape[1] != self.observation_dim:
            raise ValueError(
                f"Critic expected observation_dim={self.observation_dim}, "
                f"received {current_observation.shape[1]}"
            )
        if action.shape[1] != self.action_dim:
            raise ValueError(
                f"Critic expected action_dim={self.action_dim}, "
                f"received {action.shape[1]}"
            )
        if not torch.isfinite(current_observation).all():
            raise ValueError("Critic observation contains NaN or infinity")
        if not torch.isfinite(action).all():
            raise ValueError("Critic action contains NaN or infinity")

        state_features = self.activation(
            self.state_layer(current_observation)
        )
        joint_features = torch.cat((state_features, action), dim=-1)
        joint_features = self.activation(self.joint_layer1(joint_features))
        joint_features = self.activation(self.joint_layer2(joint_features))
        return self.q_layer(joint_features)


class TwinCritic(nn.Module):
    """Two independent critics required by TD3/TLD3."""

    def __init__(self, **critic_kwargs: object) -> None:
        super().__init__()
        self.q1 = TLD3Critic(**critic_kwargs)
        self.q2 = TLD3Critic(**critic_kwargs)

    def forward(
        self,
        current_observation: Tensor,
        action: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return (
            self.q1(current_observation, action),
            self.q2(current_observation, action),
        )


def count_trainable_parameters(module: nn.Module) -> int:
    """Return the number of trainable scalar parameters."""
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )
