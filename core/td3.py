"""Online recurrent replay and TD3/TLD3 optimizer used by simulation_08.

The actor consumes H contiguous 22-D observations. The critics deliberately use
only the current 22-D observation plus normalized action, matching the project
baseline fixed in simulation_06.
"""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/sim09_checkpoint_compatibility.py"):
    from core.td3 import checkpoint_compatibility_main
    checkpoint_compatibility_main()
    raise SystemExit

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional
import json
import argparse
import hashlib
import math
import os
import random
import tempfile

import numpy as np
import torch
from torch import Tensor, nn

from core.networks import NetworkDimensions, TLD3Actor, TwinCritic
from core.replay_buffer import OnlineSequenceReplayBuffer
from core.replay_buffer import ACTION_DIM, OBSERVATION_DIM


@dataclass(frozen=True)
class TD3Config:
    history_length: int = 6
    replay_capacity: int = 100_000
    batch_size: int = 128
    warmup_transitions: int = 5_000
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    policy_delay: int = 2
    updates_per_environment_step: int = 1
    exploration_noise_std: float = 0.15
    target_policy_noise_std: float = 0.20
    target_noise_clip: float = 0.50
    gradient_clip_norm: float = 10.0
    actor_saturation_penalty: float = 0.02
    actor_saturation_margin: float = 0.05
    maximum_linear_speed_mps: float = 0.50
    maximum_angular_speed_radps: float = 1.57

    def validate(self) -> None:
        if self.history_length <= 0:
            raise ValueError("history_length must be positive")
        if self.replay_capacity <= self.history_length:
            raise ValueError("replay_capacity must exceed history_length")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.warmup_transitions < self.batch_size:
            raise ValueError("warmup_transitions must be >= batch_size")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must lie in [0, 1]")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must lie in (0, 1]")
        if self.actor_learning_rate <= 0.0 or self.critic_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive")
        if self.policy_delay <= 0 or self.updates_per_environment_step <= 0:
            raise ValueError("policy_delay and updates_per_environment_step must be positive")
        if self.exploration_noise_std < 0.0 or self.target_policy_noise_std < 0.0:
            raise ValueError("noise standard deviations must be non-negative")
        if self.target_noise_clip < 0.0:
            raise ValueError("target_noise_clip must be non-negative")
        if self.gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.actor_saturation_penalty < 0.0:
            raise ValueError("actor_saturation_penalty must be non-negative")
        if not 0.0 < self.actor_saturation_margin < 0.5:
            raise ValueError("actor_saturation_margin must lie in (0, 0.5)")


@dataclass(frozen=True)
class UpdateMetrics:
    critic_update: int
    actor_update: int
    critic1_loss: float
    critic2_loss: float
    actor_loss: Optional[float]
    actor_policy_loss: Optional[float]
    actor_saturation_loss: Optional[float]
    action_saturation_fraction: Optional[float]
    target_q_mean: float
    q1_mean: float
    q2_mean: float




class TLD3Agent:
    """TD3 optimizer around the simulation_06 recurrent actor and twin critics."""

    def __init__(self, config: TD3Config, *, device: str = "auto", seed: int = 0) -> None:
        config.validate()
        self.config = config
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        actor_kwargs = dict(
            maximum_linear_speed_mps=config.maximum_linear_speed_mps,
            maximum_angular_speed_radps=config.maximum_angular_speed_radps,
        )
        self.actor = TLD3Actor(**actor_kwargs).to(self.device)
        self.actor_target = TLD3Actor(**actor_kwargs).to(self.device)
        self.critics = TwinCritic().to(self.device)
        self.critics_target = TwinCritic().to(self.device)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critics_target.load_state_dict(self.critics.state_dict())
        self.actor_target.eval()
        self.critics_target.eval()

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critics.parameters(), lr=config.critic_learning_rate
        )
        self.critic_updates = 0
        self.actor_updates = 0

    @torch.no_grad()
    def action(self, state_sequence: np.ndarray, *, exploration: bool, rng: np.random.Generator) -> np.ndarray:
        return self.action_with_trace(state_sequence, exploration=exploration, rng=rng)["executed_action"]

    @torch.no_grad()
    def action_with_trace(self, state_sequence: np.ndarray, *, exploration: bool, rng: np.random.Generator) -> dict[str, np.ndarray]:
        sequence = np.asarray(state_sequence, dtype=np.float32)
        if sequence.shape != (self.config.history_length, OBSERVATION_DIM):
            raise ValueError(
                f"expected actor sequence {(self.config.history_length, OBSERVATION_DIM)}, got {sequence.shape}"
            )
        tensor = torch.from_numpy(sequence).unsqueeze(0).to(self.device)
        proposal = self.actor(tensor)[0].detach().cpu().numpy().astype(np.float32)
        noise = np.zeros((ACTION_DIM,), dtype=np.float32)
        if exploration and self.config.exploration_noise_std > 0.0:
            noise = rng.normal(
                loc=0.0,
                scale=self.config.exploration_noise_std,
                size=(ACTION_DIM,),
            ).astype(np.float32)
        normalized = proposal + noise
        normalized[0] = np.clip(normalized[0], 0.0, 1.0)
        normalized[1] = np.clip(normalized[1], -1.0, 1.0)
        return {"actor_proposal": proposal, "exploration_noise": noise, "executed_action": normalized}

    @staticmethod
    def _action_saturation_loss(action: Tensor, margin: float) -> tuple[Tensor, Tensor]:
        """Penalize actor outputs inside a small band next to action limits.

        The raw penalty is reported separately from the policy objective so a
        saturated sigmoid/tanh policy cannot hide behind a seemingly improving
        ``-Q`` loss.
        """
        linear_limit_distance = torch.minimum(action[:, 0], 1.0 - action[:, 0])
        angular_limit_distance = 1.0 - action[:, 1].abs()
        distances = torch.stack((linear_limit_distance, angular_limit_distance), dim=1)
        violation = torch.relu(margin - distances) / margin
        loss = violation.square().mean()
        fraction = (distances <= margin).to(action.dtype).mean()
        return loss, fraction

    def update(self, batch: dict[str, np.ndarray]) -> UpdateMetrics:
        cfg = self.config
        state_sequence = torch.as_tensor(batch["state_sequence"], device=self.device)
        next_sequence = torch.as_tensor(batch["next_state_sequence"], device=self.device)
        current_state = torch.as_tensor(batch["current_state"], device=self.device)
        action = torch.as_tensor(batch["action"], device=self.device)
        reward = torch.as_tensor(batch["reward"], device=self.device)
        done = torch.as_tensor(batch["done"], device=self.device)
        next_current_state = next_sequence[:, -1, :]

        with torch.no_grad():
            next_action = self.actor_target(next_sequence)
            noise = torch.randn_like(next_action) * cfg.target_policy_noise_std
            noise = noise.clamp(-cfg.target_noise_clip, cfg.target_noise_clip)
            next_action = next_action + noise
            next_action[:, 0].clamp_(0.0, 1.0)
            next_action[:, 1].clamp_(-1.0, 1.0)

            target_q1, target_q2 = self.critics_target(next_current_state, next_action)
            target_q = torch.minimum(target_q1, target_q2)
            bellman_target = reward + cfg.gamma * (1.0 - done) * target_q

        q1, q2 = self.critics(current_state, action)
        critic1_loss = nn.functional.mse_loss(q1, bellman_target)
        critic2_loss = nn.functional.mse_loss(q2, bellman_target)
        critic_loss = critic1_loss + critic2_loss

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics.parameters(), cfg.gradient_clip_norm)
        self.critic_optimizer.step()
        self.critic_updates += 1

        actor_loss_value: Optional[float] = None
        actor_policy_loss_value: Optional[float] = None
        actor_saturation_loss_value: Optional[float] = None
        action_saturation_fraction_value: Optional[float] = None
        if self.critic_updates % cfg.policy_delay == 0:
            predicted_action = self.actor(state_sequence)
            # Freeze critic parameters for this backward pass while retaining the
            # derivative dQ/da needed to train the actor.
            for parameter in self.critics.parameters():
                parameter.requires_grad_(False)
            actor_q1 = self.critics.q1(current_state, predicted_action)
            actor_policy_loss = -actor_q1.mean()
            actor_saturation_loss, action_saturation_fraction = (
                self._action_saturation_loss(
                    predicted_action, cfg.actor_saturation_margin
                )
            )
            actor_loss = (
                actor_policy_loss
                + cfg.actor_saturation_penalty * actor_saturation_loss
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.gradient_clip_norm)
            self.actor_optimizer.step()
            for parameter in self.critics.parameters():
                parameter.requires_grad_(True)
            self.actor_updates += 1
            actor_loss_value = float(actor_loss.detach().cpu())
            actor_policy_loss_value = float(actor_policy_loss.detach().cpu())
            actor_saturation_loss_value = float(actor_saturation_loss.detach().cpu())
            action_saturation_fraction_value = float(
                action_saturation_fraction.detach().cpu()
            )
            self._soft_update(self.actor, self.actor_target, cfg.tau)
            self._soft_update(self.critics, self.critics_target, cfg.tau)

        return UpdateMetrics(
            critic_update=self.critic_updates,
            actor_update=self.actor_updates,
            critic1_loss=float(critic1_loss.detach().cpu()),
            critic2_loss=float(critic2_loss.detach().cpu()),
            actor_loss=actor_loss_value,
            actor_policy_loss=actor_policy_loss_value,
            actor_saturation_loss=actor_saturation_loss_value,
            action_saturation_fraction=action_saturation_fraction_value,
            target_q_mean=float(bellman_target.mean().detach().cpu()),
            q1_mean=float(q1.mean().detach().cpu()),
            q2_mean=float(q2.mean().detach().cpu()),
        )

    @torch.no_grad()
    def diagnostic_loss(self, batch: dict[str, np.ndarray]) -> UpdateMetrics:
        """Forward-only deterministic loss snapshot for one scenario category.

        Target-policy smoothing noise is intentionally omitted here so movement
        in a diagnostic curve reflects network/data changes rather than newly
        sampled target noise. No parameter or optimizer state is modified.
        """
        cfg = self.config
        state_sequence = torch.as_tensor(batch["state_sequence"], device=self.device)
        next_sequence = torch.as_tensor(batch["next_state_sequence"], device=self.device)
        current_state = torch.as_tensor(batch["current_state"], device=self.device)
        action = torch.as_tensor(batch["action"], device=self.device)
        reward = torch.as_tensor(batch["reward"], device=self.device)
        done = torch.as_tensor(batch["done"], device=self.device)
        next_current_state = next_sequence[:, -1, :]

        next_action = self.actor_target(next_sequence)
        target_q1, target_q2 = self.critics_target(next_current_state, next_action)
        target_q = torch.minimum(target_q1, target_q2)
        bellman_target = reward + cfg.gamma * (1.0 - done) * target_q
        q1, q2 = self.critics(current_state, action)
        critic1_loss = nn.functional.mse_loss(q1, bellman_target)
        critic2_loss = nn.functional.mse_loss(q2, bellman_target)
        predicted_action = self.actor(state_sequence)
        actor_q1 = self.critics.q1(current_state, predicted_action)
        actor_policy_loss = -actor_q1.mean()
        actor_saturation_loss, action_saturation_fraction = self._action_saturation_loss(
            predicted_action, cfg.actor_saturation_margin
        )
        actor_loss = (
            actor_policy_loss + cfg.actor_saturation_penalty * actor_saturation_loss
        )
        return UpdateMetrics(
            critic_update=self.critic_updates,
            actor_update=self.actor_updates,
            critic1_loss=float(critic1_loss.detach().cpu()),
            critic2_loss=float(critic2_loss.detach().cpu()),
            actor_loss=float(actor_loss.detach().cpu()),
            actor_policy_loss=float(actor_policy_loss.detach().cpu()),
            actor_saturation_loss=float(actor_saturation_loss.detach().cpu()),
            action_saturation_fraction=float(action_saturation_fraction.detach().cpu()),
            target_q_mean=float(bellman_target.mean().detach().cpu()),
            q1_mean=float(q1.mean().detach().cpu()),
            q2_mean=float(q2.mean().detach().cpu()),
        )

    @staticmethod
    @torch.no_grad()
    def _soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
        for source_parameter, target_parameter in zip(
            source.parameters(), target.parameters(), strict=True
        ):
            target_parameter.mul_(1.0 - tau)
            target_parameter.add_(source_parameter, alpha=tau)

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        environment_steps: int,
        episode_id: int,
        extra: Optional[dict[str, Any]] = None,
    ) -> Path:
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "qbot2e_tld3_checkpoint_v1",
            "config": asdict(self.config),
            "network_dimensions": asdict(
                NetworkDimensions(history_length=self.config.history_length)
            ),
            "environment_steps": int(environment_steps),
            "episode_id": int(episode_id),
            "critic_updates": int(self.critic_updates),
            "actor_updates": int(self.actor_updates),
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critics": self.critics.state_dict(),
            "critics_target": self.critics_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "extra": extra or {},
        }
        # Never expose a partially written checkpoint and never truncate the
        # previous checkpoint if serialization fails.
        temporary_fd, temporary_name = tempfile.mkstemp(
            prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
        )
        os.close(temporary_fd)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
        return output

    @staticmethod
    def _migrate_legacy_actor_state(
        actor: TLD3Actor, legacy: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Embed a 128-wide actor in the new 256-wide actor exactly."""
        migrated = {name: value.clone() for name, value in actor.state_dict().items()}
        expected = {
            "fc1.weight": (128, 128),
            "fc1.bias": (128,),
            "fc2.weight": (128, 128),
            "fc2.bias": (128,),
            "output_layer.weight": (2, 128),
            "output_layer.bias": (2,),
        }
        for name, shape in expected.items():
            if name not in legacy or tuple(legacy[name].shape) != shape:
                raise ValueError(
                    f"unsupported legacy actor tensor {name}: "
                    f"shape={tuple(legacy[name].shape) if name in legacy else 'missing'}, "
                    f"expected={shape}"
                )
        for name, value in legacy.items():
            if name.startswith("lstm."):
                if name not in migrated or migrated[name].shape != value.shape:
                    raise ValueError(f"legacy actor LSTM tensor mismatch: {name}")
                migrated[name].copy_(value)

        migrated["fc1.weight"][:128].copy_(legacy["fc1.weight"])
        migrated["fc1.bias"][:128].copy_(legacy["fc1.bias"])
        # The preserved 128-wide path must not initially depend on new fc1
        # units. Extra fc2 units remain trainable but initially have zero
        # influence on the action output.
        migrated["fc2.weight"][:128].zero_()
        migrated["fc2.weight"][:128, :128].copy_(legacy["fc2.weight"])
        migrated["fc2.bias"][:128].copy_(legacy["fc2.bias"])
        migrated["output_layer.weight"].zero_()
        migrated["output_layer.weight"][:, :128].copy_(
            legacy["output_layer.weight"]
        )
        migrated["output_layer.bias"].copy_(legacy["output_layer.bias"])
        return migrated

    @staticmethod
    def _migrate_legacy_critics_state(
        critics: TwinCritic, legacy: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        """Embed each old 128-wide critic in the new two-layer 512 network."""
        migrated = {
            name: value.clone() for name, value in critics.state_dict().items()
        }
        for prefix in ("q1.", "q2."):
            expected = {
                f"{prefix}state_layer.weight": (128, OBSERVATION_DIM),
                f"{prefix}state_layer.bias": (128,),
                f"{prefix}joint_layer.weight": (128, 128 + ACTION_DIM),
                f"{prefix}joint_layer.bias": (128,),
                f"{prefix}q_layer.weight": (1, 128),
                f"{prefix}q_layer.bias": (1,),
            }
            for name, shape in expected.items():
                if name not in legacy or tuple(legacy[name].shape) != shape:
                    raise ValueError(
                        f"unsupported legacy critic tensor {name}: "
                        f"shape={tuple(legacy[name].shape) if name in legacy else 'missing'}, "
                        f"expected={shape}"
                    )

            state_weight = migrated[f"{prefix}state_layer.weight"]
            state_bias = migrated[f"{prefix}state_layer.bias"]
            state_weight[:128].copy_(legacy[f"{prefix}state_layer.weight"])
            state_bias[:128].copy_(legacy[f"{prefix}state_layer.bias"])

            joint1_weight = migrated[f"{prefix}joint_layer1.weight"]
            joint1_bias = migrated[f"{prefix}joint_layer1.bias"]
            joint1_weight[:128].zero_()
            old_joint = legacy[f"{prefix}joint_layer.weight"]
            joint1_weight[:128, :128].copy_(old_joint[:, :128])
            joint1_weight[:128, 512 : 512 + ACTION_DIM].copy_(
                old_joint[:, 128 : 128 + ACTION_DIM]
            )
            joint1_bias[:128].copy_(legacy[f"{prefix}joint_layer.bias"])

            joint2_weight = migrated[f"{prefix}joint_layer2.weight"]
            joint2_bias = migrated[f"{prefix}joint_layer2.bias"]
            joint2_weight.zero_()
            joint2_weight[:128, :128].copy_(
                torch.eye(128, dtype=joint2_weight.dtype, device=joint2_weight.device)
            )
            joint2_bias.zero_()

            q_weight = migrated[f"{prefix}q_layer.weight"]
            q_weight.zero_()
            q_weight[:, :128].copy_(legacy[f"{prefix}q_layer.weight"])
            migrated[f"{prefix}q_layer.bias"].copy_(legacy[f"{prefix}q_layer.bias"])
        return migrated

    def load_checkpoint(
        self,
        path: str | Path,
        *,
        load_optimizers: bool = True,
        migrate_legacy_architecture: bool = False,
    ) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        payload = torch.load(source, map_location=self.device, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError(
                f"checkpoint payload must be a dict, got {type(payload).__name__}"
            )
        if payload.get("format") != "qbot2e_tld3_checkpoint_v1":
            raise ValueError(f"unsupported checkpoint format={payload.get('format')!r}")
        required = ("actor", "actor_target", "critics", "critics_target")
        missing = [name for name in required if name not in payload]
        if missing:
            raise ValueError(f"checkpoint is missing model states: {missing}")
        if load_optimizers:
            optimizer_missing = [
                name
                for name in ("actor_optimizer", "critic_optimizer")
                if name not in payload
            ]
            if optimizer_missing:
                raise ValueError(
                    f"checkpoint is missing optimizer states: {optimizer_missing}"
                )
        architecture_migrated = False
        try:
            self.actor.load_state_dict(payload["actor"])
            self.actor_target.load_state_dict(payload["actor_target"])
            self.critics.load_state_dict(payload["critics"])
            self.critics_target.load_state_dict(payload["critics_target"])
        except RuntimeError:
            if not migrate_legacy_architecture:
                raise
            self.actor.load_state_dict(
                self._migrate_legacy_actor_state(self.actor, payload["actor"])
            )
            self.actor_target.load_state_dict(
                self._migrate_legacy_actor_state(
                    self.actor_target, payload["actor_target"]
                )
            )
            self.critics.load_state_dict(
                self._migrate_legacy_critics_state(self.critics, payload["critics"])
            )
            self.critics_target.load_state_dict(
                self._migrate_legacy_critics_state(
                    self.critics_target, payload["critics_target"]
                )
            )
            architecture_migrated = True
        if load_optimizers and not architecture_migrated:
            self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
            self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.critic_updates = int(payload.get("critic_updates", 0))
        self.actor_updates = int(payload.get("actor_updates", 0))
        payload["architecture_migrated"] = architecture_migrated
        payload["optimizer_state_loaded"] = bool(
            load_optimizers and not architecture_migrated
        )
        return payload

    def config_json(self) -> str:
        return json.dumps(asdict(self.config), sort_keys=True)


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


def checkpoint_compatibility_main() -> None:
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



main = checkpoint_compatibility_main

if __name__ == "sim09_checkpoint_compatibility":
    import sys
    from core import td3 as _canonical_td3
    sys.modules[__name__] = _canonical_td3
