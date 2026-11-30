"""Read-only verification and history lookup for Episode Handler artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class EpisodeArtifactError(RuntimeError):
    pass


def _load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EpisodeArtifactError(f"ARTIFACT_UNREADABLE:{path.name}") from exc


def verify_episode_artifacts(run_directory: Path) -> dict[str, Any]:
    """Verify the handler-owned files listed by ``checksum_manifest.json``."""
    directory = run_directory.resolve()
    manifest = _load(directory / "checksum_manifest.json")
    expected = manifest.get("sha256")
    if not isinstance(expected, dict) or not expected:
        raise EpisodeArtifactError("CHECKSUM_MANIFEST_INVALID")
    actual: dict[str, str] = {}
    for name, digest in expected.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise EpisodeArtifactError("CHECKSUM_MANIFEST_INVALID")
        path = directory / name
        if not path.is_file():
            raise EpisodeArtifactError(f"ARTIFACT_MISSING:{name}")
        observed = hashlib.sha256(path.read_bytes()).hexdigest()
        if observed != digest:
            raise EpisodeArtifactError(f"ARTIFACT_CHECKSUM_MISMATCH:{name}")
        actual[name] = observed
    return {"run_id": manifest.get("run_id"), "verified_files": actual}


def reconstruct_history(run_directory: Path, *, step_index: int, history_length: int) -> list[str]:
    """Return recorded observation references for one transition, without data mutation."""
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    verify_episode_artifacts(run_directory)
    directory = run_directory.resolve()
    rows = _load(directory / "transitions.json")
    observations = _load(directory / "observations_index.json")
    if not isinstance(rows, list):
        raise EpisodeArtifactError("TRANSITIONS_NOT_LIST")
    if not isinstance(observations, list):
        raise EpisodeArtifactError("OBSERVATIONS_NOT_LIST")
    matches = [row for row in rows if isinstance(row, dict) and row.get("step_index") == step_index]
    if len(matches) != 1:
        raise EpisodeArtifactError("TRANSITION_NOT_UNIQUE")
    references = matches[0].get("history_slot_refs")
    if not isinstance(references, list) or not all(isinstance(ref, str) for ref in references):
        raise EpisodeArtifactError("HISTORY_REFS_INVALID")
    observation_refs = [item.get("ref") for item in observations if isinstance(item, dict)]
    if len(observation_refs) != len(observations) or len(set(observation_refs)) != len(observation_refs):
        raise EpisodeArtifactError("OBSERVATION_INDEX_INVALID")
    if step_index < 0 or step_index >= len(observation_refs):
        raise EpisodeArtifactError("STEP_INDEX_OUT_OF_CHRONOLOGY")
    expected = observation_refs[max(0, step_index + 1 - history_length):step_index + 1]
    if references != expected:
        raise EpisodeArtifactError("HISTORY_NOT_CONTIGUOUS_SOURCE_CHRONOLOGY")
    # The writer never fabricates warm-up slots. Returning fewer than H is
    # therefore correct and preserves its original chronology.
    return references
