"""Persist unconfirmed episode transitions without admitting them to replay."""
from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import uuid
import os

import numpy as np


def save_unverified_episode(root: Path, *, metadata: dict, transitions: tuple) -> Path:
    """Create a new inspection directory with numeric, non-pickled replay data.

    The directory is only exposed under its final name after both files have
    been written. Existing evidence is never overwritten.
    """
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    final = root / f"unverified-{token}"
    staging = Path(tempfile.mkdtemp(prefix=f".pending-{token}-", dir=root))
    for transition in transitions:
        transition.validate()
    state = np.stack([t.state for t in transitions]) if transitions else np.empty((0, 22), dtype=np.float32)
    next_state = np.stack([t.next_state for t in transitions]) if transitions else np.empty((0, 22), dtype=np.float32)
    action = np.stack([t.action for t in transitions]) if transitions else np.empty((0, 2), dtype=np.float32)
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, state=state, next_state=next_state, action=action,
        reward=np.asarray([t.reward for t in transitions], dtype=np.float32),
        done=np.asarray([t.done for t in transitions], dtype=np.bool_),
        episode_id=np.asarray([t.episode_id for t in transitions], dtype=np.int64),
        step_index=np.asarray([t.step_index for t in transitions], dtype=np.int64),
        scenario_id=np.asarray([t.scenario_id for t in transitions], dtype=str),
        scenario_category=np.asarray([t.scenario_category for t in transitions], dtype=str),
        outcome=np.asarray([t.outcome for t in transitions], dtype=str),
    )
    (staging / "transitions.npz").write_bytes(buffer.getvalue())
    content = {**metadata, "status": "UNVERIFIED_NOT_ADMITTED", "transition_count": len(transitions),
               "transition_file": "transitions.npz"}
    (staging / "inspection.json").write_text(json.dumps(content, sort_keys=True, indent=2, allow_nan=False) + "\n")
    os.rename(staging, final)
    return final
