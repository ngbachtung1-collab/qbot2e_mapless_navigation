#!/usr/bin/env python3
"""Paired MATLAB recording for recurrent actor inference."""
from __future__ import annotations
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.io import savemat

class ActorMatRecorder:
    """Collect exact actor inputs/outputs and write MATLAB v5 MAT files."""
    def __init__(self, output_directory: str | Path, history_length: int = 9) -> None:
        self.output_directory = Path(output_directory).expanduser().resolve()
        self.history_length = int(history_length)
        if self.history_length <= 0:
            raise ValueError("history_length must be positive")
        self._inputs: list[np.ndarray] = []
        self._outputs: list[np.ndarray] = []
        self._scenario_ids: list[int] = []
        self._cycle_ids: list[int] = []
        self._timestamps: list[float] = []
        self._pending: Optional[tuple[int, int, float, np.ndarray]] = None
        self._next_cycle_by_scenario: dict[int, int] = {}

    @property
    def sample_count(self) -> int:
        return len(self._inputs)

    def record_input(self, actor_input: np.ndarray, scenario_id: int, timestamp: float) -> None:
        """Copy the exact history immediately before actor inference."""
        if self._pending is not None:
            raise RuntimeError("actor input has no paired actor output")
        value = np.asarray(actor_input)
        expected = (self.history_length, 22)
        if value.shape != expected:
            raise ValueError(f"actor input shape must be {expected}, got {value.shape}")
        if value.dtype != np.float32:
            raise ValueError(f"actor input dtype must be float32, got {value.dtype}")
        if not np.isfinite(value).all():
            raise ValueError("actor input contains non-finite values")
        scenario_id = int(scenario_id)
        cycle_id = self._next_cycle_by_scenario.get(scenario_id, 1)
        self._pending = (scenario_id, cycle_id, float(timestamp), value.copy())

    def record_output(self, actor_output: np.ndarray) -> None:
        """Copy the normalized actor output before physical action scaling."""
        if self._pending is None:
            raise RuntimeError("actor output has no paired actor input")
        value = np.asarray(actor_output)
        if value.shape != (2,):
            raise ValueError(f"actor output shape must be (2,), got {value.shape}")
        if not np.issubdtype(value.dtype, np.floating) or not np.isfinite(value).all():
            raise ValueError("actor output must contain two finite floating-point values")
        scenario_id, cycle_id, timestamp, actor_input = self._pending
        self._inputs.append(actor_input)
        self._outputs.append(value.astype(np.float32, copy=True))
        self._scenario_ids.append(scenario_id)
        self._cycle_ids.append(cycle_id)
        self._timestamps.append(timestamp)
        self._next_cycle_by_scenario[scenario_id] = cycle_id + 1
        self._pending = None

    def save(self) -> tuple[Path, Path]:
        """Validate all pairs and atomically replace both MAT files."""
        if self._pending is not None:
            raise RuntimeError("cannot save with an unpaired actor input")
        if not self._inputs:
            raise RuntimeError("cannot save an empty actor recording")
        actor_input = np.stack(self._inputs).astype(np.float32, copy=False)
        actor_output = np.stack(self._outputs).astype(np.float32, copy=False)
        scenario_id = np.asarray(self._scenario_ids, dtype=np.int32).reshape(-1, 1)
        cycle_id = np.asarray(self._cycle_ids, dtype=np.int64).reshape(-1, 1)
        timestamp = np.asarray(self._timestamps, dtype=np.float64).reshape(-1, 1)
        count = actor_input.shape[0]
        if actor_input.shape != (count, self.history_length, 22):
            raise RuntimeError(f"invalid actor_input shape {actor_input.shape}")
        if actor_output.shape != (count, 2):
            raise RuntimeError(f"invalid actor_output shape {actor_output.shape}")
        if not all(a.shape == (count, 1) for a in (scenario_id, cycle_id, timestamp)):
            raise RuntimeError("record metadata does not match sample count")
        self.output_directory.mkdir(parents=True, exist_ok=True)
        input_path = self.output_directory / "actor_input.mat"
        output_path = self.output_directory / "actor_output.mat"
        input_tmp = self.output_directory / ".actor_input.mat.tmp"
        output_tmp = self.output_directory / ".actor_output.mat.tmp"
        common = {"scenario_id": scenario_id, "cycle_id": cycle_id, "timestamp": timestamp}
        savemat(input_tmp, {"actor_input": actor_input, **common}, appendmat=False, do_compression=True)
        savemat(output_tmp, {"actor_output": actor_output, **common}, appendmat=False, do_compression=True)
        input_tmp.replace(input_path)
        output_tmp.replace(output_path)
        return input_path, output_path
