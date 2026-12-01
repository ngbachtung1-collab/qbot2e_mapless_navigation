#!/usr/bin/env python3
"""Collect H=6 observations and run the TLD3 actor in safe dry-run mode."""

from __future__ import annotations

if __name__ == "__main__" and __file__.endswith("/tld3_actor_node.py"):
    from deploy import main
    main()
    raise SystemExit

import math
import sys
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
import torch
from geometry_msgs.msg import Twist
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from qbot2e_sim.msg import QbotObservation
from core.metrics import PlannerTimingPublisher
from core.networks import OBSERVATION_DIM, TLD3Actor


class TLD3ActorNode(Node):
    """Build a contiguous observation history and evaluate one actor."""

    def __init__(self) -> None:
        super().__init__("qbot_tld3_actor")

        self.declare_parameter("observation_topic", "/qbot2e/observation")
        self.declare_parameter("command_topic", "/qbot2e/policy_cmd_vel")
        self.declare_parameter("history_length", 6)
        self.declare_parameter("maximum_sequence_gap_s", 0.25)
        self.declare_parameter("observation_timeout_s", 0.50)
        self.declare_parameter("log_every_n_inferences", 10)
        self.declare_parameter("checkpoint_path", "")
        self.declare_parameter("device", "auto")
        self.declare_parameter("enable_motion", False)
        self.declare_parameter("maximum_linear_speed_mps", 0.50)
        self.declare_parameter("maximum_angular_speed_radps", 1.57)

        self._observation_topic = str(
            self.get_parameter("observation_topic").value
        )
        self._command_topic = str(self.get_parameter("command_topic").value)
        self._history_length = int(self.get_parameter("history_length").value)
        self._maximum_gap_s = float(
            self.get_parameter("maximum_sequence_gap_s").value
        )
        self._observation_timeout_s = float(
            self.get_parameter("observation_timeout_s").value
        )
        self._log_every = max(
            1,
            int(self.get_parameter("log_every_n_inferences").value),
        )
        self._checkpoint_path = str(
            self.get_parameter("checkpoint_path").value
        ).strip()
        requested_device = str(self.get_parameter("device").value).strip()
        self._enable_motion = bool(self.get_parameter("enable_motion").value)
        self._maximum_linear_speed = float(
            self.get_parameter("maximum_linear_speed_mps").value
        )
        self._maximum_angular_speed = float(
            self.get_parameter("maximum_angular_speed_radps").value
        )

        self._validate_parameters(requested_device)
        self._device = self._resolve_device(requested_device)

        torch.manual_seed(7)
        self._actor = TLD3Actor(
            maximum_linear_speed_mps=self._maximum_linear_speed,
            maximum_angular_speed_radps=self._maximum_angular_speed,
        ).to(self._device)
        self._checkpoint_loaded = self._load_checkpoint(self._checkpoint_path)
        self._actor.eval()

        if self._enable_motion and not self._checkpoint_loaded:
            raise RuntimeError(
                "enable_motion=true is forbidden without a valid trained "
                "checkpoint. Run in dry mode or provide checkpoint_path."
            )
        if not self._enable_motion and self._command_topic == "/cmd_vel":
            raise RuntimeError(
                "Dry-run mode cannot publish to /cmd_vel. Use the default "
                "/qbot2e/policy_cmd_vel topic."
            )
        if self._enable_motion and self._command_topic != "/cmd_vel":
            self._log(
                "warning",
                "safety",
                "command-topic",
                "nonstandard",
                f"Motion is enabled but command_topic={self._command_topic!r}.",
            )

        self._history: deque[np.ndarray] = deque(maxlen=self._history_length)
        self._last_observation_receipt: Optional[float] = None
        self._last_sequence_reset_reason = ""
        self._inference_count = 0
        self._warmup_count_last_logged = -1
        self._watchdog_stop_sent = False
        self._planner_timing = PlannerTimingPublisher(self, "tld3")

        self._command_publisher = self.create_publisher(
            Twist,
            self._command_topic,
            10,
        )
        self._subscription = self.create_subscription(
            QbotObservation,
            self._observation_topic,
            self._on_observation_guarded,
            qos_profile_sensor_data,
        )
        self._watchdog_timer = self.create_timer(0.10, self._watchdog_guarded)

        mode = "motion-enabled" if self._enable_motion else "dry-run"
        checkpoint = self._checkpoint_path or "none/untrained"
        self._log(
            "info",
            "startup",
            "tld3-actor",
            "ready",
            (
                f"mode={mode}, observation={self._observation_topic}, "
                f"command={self._command_topic}, H={self._history_length}, "
                f"device={self._device}, checkpoint={checkpoint}"
            ),
        )
        self._log(
            "info",
            "policy",
            "action-contract",
            "units",
            (
                "actor normalized output=(v_norm in [0,1], "
                "omega_norm in [-1,1]); physical conversion=(m/s, rad/s)"
            ),
        )

    def _validate_parameters(self, requested_device: str) -> None:
        if self._history_length <= 0:
            raise ValueError("history_length must be positive")
        if self._maximum_gap_s <= 0.0:
            raise ValueError("maximum_sequence_gap_s must be positive")
        if self._observation_timeout_s <= 0.0:
            raise ValueError("observation_timeout_s must be positive")
        if self._maximum_linear_speed <= 0.0:
            raise ValueError("maximum_linear_speed_mps must be positive")
        if self._maximum_angular_speed <= 0.0:
            raise ValueError("maximum_angular_speed_radps must be positive")
        if requested_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")

    @staticmethod
    def _resolve_device(requested_device: str) -> torch.device:
        if requested_device == "auto":
            return torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        if requested_device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "device=cuda requested but torch.cuda.is_available() is False"
            )
        return torch.device(requested_device)

    def _load_checkpoint(self, checkpoint_path: str) -> bool:
        if not checkpoint_path:
            return False

        path = Path(checkpoint_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Actor checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=self._device)
        if isinstance(checkpoint, dict) and "actor_state_dict" in checkpoint:
            state_dict = checkpoint["actor_state_dict"]
            stored_history = checkpoint.get("history_length")
            if stored_history is not None and int(stored_history) != self._history_length:
                raise ValueError(
                    f"Checkpoint history_length={stored_history} differs from "
                    f"runtime H={self._history_length}"
                )
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise TypeError("Checkpoint must contain a PyTorch state dictionary")

        self._actor.load_state_dict(state_dict, strict=True)
        return True

    def _log(
        self,
        level: str,
        subsystem: str,
        channel: str,
        event: str,
        message: str,
    ) -> None:
        text = f"[{subsystem}][{channel}][{event}] {message}"
        logger = self.get_logger()
        if level == "debug":
            logger.debug(text)
        elif level == "info":
            logger.info(text)
        elif level in {"warning", "warn"}:
            logger.warning(text)
        elif level == "error":
            logger.error(text)
        elif level in {"fatal", "critical"}:
            logger.fatal(text)
        else:
            logger.error(
                f"[logging][{channel}][error] unsupported level={level!r}; {message}"
            )

    def _log_exception(self, channel: str, error: BaseException) -> None:
        trace = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        self._log(
            "error",
            "process",
            channel,
            "exception",
            f"{type(error).__name__}: {error}\n{trace}",
        )

    def _on_observation_guarded(self, message: QbotObservation) -> None:
        try:
            self._on_observation(message)
        except Exception as error:
            self._log_exception("observation-callback", error)
            if self._enable_motion:
                self._publish_stop("observation callback failed")

    def _on_observation(self, message: QbotObservation) -> None:
        now = time.monotonic()

        vector = np.asarray(message.vector, dtype=np.float32)
        if vector.shape != (OBSERVATION_DIM,):
            raise ValueError(
                f"Expected observation shape ({OBSERVATION_DIM},), "
                f"received {vector.shape}"
            )
        if not np.isfinite(vector).all():
            raise ValueError("Observation contains NaN or infinity")

        if self._last_observation_receipt is not None:
            gap_s = now - self._last_observation_receipt
            if gap_s > self._maximum_gap_s:
                self._reset_sequence(
                    f"gap={gap_s:.3f}s exceeded {self._maximum_gap_s:.3f}s"
                )

        self._last_observation_receipt = now
        self._watchdog_stop_sent = False
        self._history.append(vector.copy())

        if len(self._history) < self._history_length:
            if len(self._history) != self._warmup_count_last_logged:
                self._warmup_count_last_logged = len(self._history)
                self._log(
                    "info",
                    "sequence",
                    "history",
                    "warming",
                    f"collected={len(self._history)}/{self._history_length}",
                )
            return

        sequence_np = np.stack(tuple(self._history), axis=0)
        sequence = torch.from_numpy(sequence_np).unsqueeze(0).to(self._device)

        def infer_action() -> tuple[np.ndarray, np.ndarray]:
            with torch.no_grad():
                normalized_action = self._actor(sequence)
                physical_action = self._actor.to_physical(normalized_action)
            return (
                normalized_action.squeeze(0).cpu().numpy(),
                physical_action.squeeze(0).cpu().numpy(),
            )

        (normalized, physical), compute_time_ms = self._planner_timing.measure(
            infer_action
        )

        if not np.isfinite(normalized).all() or not np.isfinite(physical).all():
            raise FloatingPointError("Actor produced NaN or infinity")
        self._planner_timing.publish_sample(compute_time_ms)

        self._inference_count += 1

        # Always publish to the configured output topic. The default topic is
        # diagnostic-only and is not bridged to Gazebo. Publishing to /cmd_vel
        # is blocked unless motion is explicitly enabled with a checkpoint.
        command = Twist()
        command.linear.x = float(physical[0])
        command.angular.z = float(physical[1])
        self._command_publisher.publish(command)

        if self._inference_count == 1 or self._inference_count % self._log_every == 0:
            self._log(
                "info",
                "policy",
                "actor",
                "inference",
                (
                    f"count={self._inference_count}, "
                    f"normalized=(v={normalized[0]:.4f}, "
                    f"omega={normalized[1]:.4f}), "
                    f"physical=(v={physical[0]:.4f} m/s, "
                    f"omega={physical[1]:.4f} rad/s), "
                    f"output_topic={self._command_topic}, motion_enabled={self._enable_motion}"
                ),
            )

    def _reset_sequence(self, reason: str) -> None:
        self._history.clear()
        self._warmup_count_last_logged = -1
        if reason != self._last_sequence_reset_reason:
            self._last_sequence_reset_reason = reason
            self._log(
                "warning",
                "sequence",
                "history",
                "reset",
                reason,
            )

    def _watchdog_guarded(self) -> None:
        try:
            self._watchdog()
        except Exception as error:
            self._log_exception("watchdog", error)

    def _watchdog(self) -> None:
        if self._last_observation_receipt is None:
            return

        age_s = time.monotonic() - self._last_observation_receipt
        if age_s <= self._observation_timeout_s:
            return

        # Enter the stale state only once. Repeated age values must not clear
        # the same already-empty sequence or spam one warning every 0.1 s.
        if self._watchdog_stop_sent:
            return

        self._reset_sequence(
            f"observation age={age_s:.3f}s exceeded "
            f"{self._observation_timeout_s:.3f}s"
        )
        self._publish_stop("observation watchdog timeout")
        self._watchdog_stop_sent = True

    def _publish_stop(self, reason: str) -> None:
        self._command_publisher.publish(Twist())
        self._log(
            "warning",
            "safety",
            "cmd-vel",
            "stop",
            reason,
        )

    def stop_robot_on_shutdown(self) -> None:
        if rclpy.ok():
            self._publish_stop("actor node shutdown")


def main(args: Optional[list[str]] = None) -> None:
    print(
        "[process][qbot-tld3-actor][starting] Python process entered main().",
        flush=True,
    )

    node: Optional[TLD3ActorNode] = None
    initialized = False
    exit_code = 0

    try:
        rclpy.init(args=args)
        initialized = True
        node = TLD3ActorNode()
        node._log(
            "info",
            "process",
            "executor",
            "spinning",
            "Entering rclpy.spin().",
        )
        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        print(
            "[shutdown][qbot-tld3-actor][requested] executor shutdown received.",
            flush=True,
        )

    except Exception as error:
        exit_code = 1
        trace = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
        if node is not None and rclpy.ok():
            node.get_logger().fatal(
                f"[process][qbot-tld3-actor][fatal] "
                f"{type(error).__name__}: {error}\n{trace}"
            )
        else:
            print(
                f"[process][qbot-tld3-actor][fatal] "
                f"{type(error).__name__}: {error}\n{trace}",
                file=sys.stderr,
                flush=True,
            )

    finally:
        if node is not None:
            try:
                node.stop_robot_on_shutdown()
                node.destroy_node()
            except Exception as error:
                print(
                    f"[shutdown][qbot-tld3-actor][destroy-error] "
                    f"{type(error).__name__}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
                exit_code = 1

        if initialized and rclpy.ok():
            rclpy.shutdown()

        print(
            f"[shutdown][qbot-tld3-actor][complete] exit_code={exit_code}",
            flush=True,
        )

    if exit_code != 0:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
elif __name__ == "tld3_actor_node":
    # Preserve the former wrapper's installed class and entry-point imports.
    from deploy import TLD3ActorNode, main
