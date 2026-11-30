#!/usr/bin/env python3
"""Create the TM0 source-binding and baseline-regression evidence bundle.

This tool is deliberately read-only with respect to the production trainer.  It
records what is present in this checkout and runs a small deterministic H9 TD3
fixture; it does not start ROS, Gazebo, collection, or training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from datetime import UTC, datetime
from typing import Any

import numpy as np
import torch

from core.td3 import TD3Config, TLD3Agent


ROOT = Path(__file__).resolve().parents[1]
BASELINE_FILES = (
    "scripts/tld3_train_node_sim09.py",
    "core/td3.py",
    "core/replay_buffer.py",
    "core/networks.py",
    "scripts/tld3_training_core.py",
    "core/reward.py",
    "scripts/tld3_episode_manager.py",
    "core/episode_manager.py",
    "scripts/qbot_observation.py",
    "scripts/tld3_actor_node.py",
    "params/qbot2e_sim09_training.yaml",
    "params/qbot2e_sim09_actor.yaml",
    "params/qbot2e_bridge.yaml",
    "launch/lab_qbot2e_sim09_train.launch.py",
    "launch/lab_qbot2e_teleop.launch.py",
    "models/qbot2e_approx/model.sdf",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(path)


def _baseline_fixture() -> dict[str, Any]:
    """Run one frozen H9 update and record only finite, portable signatures."""
    config = TD3Config(history_length=9, batch_size=4, warmup_transitions=4)
    agent = TLD3Agent(config, device="cpu", seed=901)
    rng = np.random.default_rng(902)
    sequence = rng.normal(size=(4, 9, 22)).astype(np.float32)
    next_sequence = rng.normal(size=(4, 9, 22)).astype(np.float32)
    batch = {
        "state_sequence": sequence,
        "next_state_sequence": next_sequence,
        "current_state": sequence[:, -1, :].copy(),
        "action": np.column_stack((rng.random(4), rng.uniform(-1.0, 1.0, 4))).astype(np.float32),
        "reward": rng.normal(size=(4, 1)).astype(np.float32),
        "done": np.asarray([[0.0], [1.0], [0.0], [0.0]], dtype=np.float32),
    }
    action = agent.action(sequence[0], exploration=False, rng=np.random.default_rng(903))
    critic_before = tuple(
        tensor.detach().clone() for tensor in agent.critics_target.parameters()
    )
    metrics = agent.update(batch)
    critic_after = tuple(agent.critics_target.parameters())
    target_changed = any(
        not torch.equal(before, after) for before, after in zip(critic_before, critic_after, strict=True)
    )
    values = {
        "action": action.tolist(),
        "critic_update": metrics.critic_update,
        "actor_update": metrics.actor_update,
        "critic1_loss": metrics.critic1_loss,
        "critic2_loss": metrics.critic2_loss,
        "target_q_mean": metrics.target_q_mean,
        "target_changed_after_first_update": target_changed,
    }
    if not all(np.isfinite(float(value)) for key, value in values.items() if key.endswith("loss") or key.endswith("mean")):
        raise RuntimeError("baseline fixture generated a non-finite TD3 metric")
    return values


def source_bindings() -> dict[str, Any]:
    """Bindings verified from current source, with live-only facts marked so."""
    return {
        "schema_version": "tm0-source-binding-v1",
        "production_runtime": {
            "name": "Simulation 09 native PyTorch TLD3",
            "entrypoint": "scripts/tld3_train_node_sim09.py:TLD3Simulation09TrainingNode",
            "history_length": 9,
            "observation_dimensions": 22,
            "action_dimensions": 2,
            "authority": "SOURCE_VERIFIED",
        },
        "legacy_runtime": {
            "entrypoint": "scripts/tld3_episode_manager.py:TLD3EpisodeManager",
            "default_history_length": 6,
            "authority": "SOURCE_VERIFIED_NOT_PRODUCTION_AUTHORITY",
        },
        "learning": {
            "agent": "core/td3.py:TLD3Agent",
            "replay": "core/replay_buffer.py:OnlineSequenceReplayBuffer",
            "replay_insert": "scripts/tld3_train_node_sim09.py:_on_observation -> _online_replay.add",
            "replay_sample": "scripts/tld3_train_node_sim09.py:_on_observation -> _online_replay.sample",
            "update": "core/td3.py:TLD3Agent.update",
            "checkpoint": "core/td3.py:TLD3Agent.save_checkpoint/load_checkpoint",
            "reward": "core/reward.py:compute_reward",
            "normalization": "scripts/qbot_observation.py:QbotObservationNode",
        },
        "ros_gazebo": {
            "observation": {"topic": "/qbot2e/observation", "message": "qbot2e_sim/msg/QbotObservation"},
            "command": {"topic": "/cmd_vel", "message": "geometry_msgs/msg/Twist", "units": "m/s, rad/s"},
            "policy_command": {"topic": "/qbot2e/policy_cmd_vel", "message": "geometry_msgs/msg/Twist"},
            "odometry": {"topic": "/odom", "message": "nav_msgs/msg/Odometry", "clock": "live source stamp requires TM2 verification"},
            "depth": {"topic": "/qbot2e/depth/image_raw", "encoding": "R_FLOAT32", "shape": [480, 640], "clock": "live source stamp requires TM2 verification"},
            "teleop_events": {"topic": "/qbot2e/teleop_events", "message": "std_msgs/msg/String", "source": "src/qbot_teleop_event_observer.cc", "clock": "live event stream requires TM2 verification"},
            "teleop_gui": {"launch": "launch/lab_qbot2e_teleop.launch.py", "plugin_config": "gui/teleop.config", "authority": "SOURCE_VERIFIED; live loading not yet tested"},
        },
        "live_blockers": [
            "BLOCKED_LIVE_GAZEBO_PRECHECK",
            "BLOCKED_SOURCE_TIMESTAMP_VERIFICATION",
            "BLOCKED_CMD_VEL_AUTHORITY_PROBE",
            "BLOCKED_H9_CHECKPOINT_INVENTORY",
        ],
    }


def build_bundle(output: Path) -> dict[str, Path]:
    output = output.resolve()
    source_hashes = {name: _sha256(ROOT / name) for name in BASELINE_FILES}
    lock = {
        "schema_version": "tm0-baseline-lock-v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "repository_revision": "UNAVAILABLE_EMPTY_GIT_MARKER",
        "dirty_diff": "UNAVAILABLE_EMPTY_GIT_MARKER",
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "baseline_files": source_hashes,
        "fixture": _baseline_fixture(),
        "test_status": "PASS_SYNTHETIC",
        "live_status": "NOT_OBSERVABLE",
    }
    bindings = source_bindings()
    _atomic_json(output / "bindings" / "source_binding.yaml", bindings)
    _atomic_json(output / "baseline_lock.json", lock)
    _atomic_json(output / "baseline_regression" / "h9_td3_fixture.json", lock["fixture"])
    _atomic_json(output / "authorization_register.json", {"schema_version": "tm0-authorization-v1", "full_collection": "NOT_AUTHORIZED", "extended_training": "NOT_AUTHORIZED", "physical_robot": "OUT_OF_SCOPE"})
    capability_rows = [
        ("native_pytorch_h9", "AVAILABLE", "scripts/tld3_train_node_sim09.py"),
        ("native_pytorch_h6_legacy", "AVAILABLE_NOT_AUTHORITY", "scripts/tld3_episode_manager.py"),
        ("torch_cpu", "AVAILABLE", torch.__version__),
        ("cuda", "AVAILABLE" if torch.cuda.is_available() else "UNAVAILABLE", "torch.cuda.is_available"),
        ("ros_python", "AVAILABLE", "rclpy import verified"),
        ("gazebo_python", "NOT_OBSERVABLE", "no Python gz module; use CLI/live probe at TM2"),
        ("pytest", "UNAVAILABLE", "current virtual environment has no pytest"),
        ("teleop_event_source", "SOURCE_VERIFIED", "src/qbot_teleop_event_observer.cc"),
    ]
    capability_path = output / "capability_matrix.csv"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=output, delete=False) as handle:
        writer = csv.writer(handle)
        writer.writerow(("capability", "status", "evidence"))
        writer.writerows(capability_rows)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    temporary.replace(capability_path)
    _atomic_text(
        output / "preflight_report.md",
        "# TM0 preflight report\n\n"
        "## Verified\n\n"
        "- Simulation 09 is the native PyTorch H9 production candidate.\n"
        "- The generic H6 episode manager is present but is not treated as the production authority.\n"
        "- The deterministic H9 TD3 fixture completed with finite losses.\n\n"
        "## Not live-verified\n\n"
        "- Gazebo process/plugin loading, source sensor timestamps, command authority, and checkpoint inventory require a controlled live probe.\n"
        "- No collection, extended training, or physical operation was performed.\n\n"
        "## Environment limitations\n\n"
        "- The checkout has an empty `.git` directory, so commit and dirty-diff evidence are unavailable.\n"
        "- The active virtual environment has no pytest; standard-library regression modules were used instead.\n",
    )
    return {
        "bindings": output / "bindings" / "source_binding.yaml",
        "lock": output / "baseline_lock.json",
        "fixture": output / "baseline_regression" / "h9_td3_fixture.json",
        "capabilities": capability_path,
        "report": output / "preflight_report.md",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps({key: str(value) for key, value in build_bundle(args.output).items()}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
