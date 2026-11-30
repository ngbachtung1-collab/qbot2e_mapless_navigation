"""Future-handler contract for safe expert-recorder episode boundaries."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

REQUIRED_IDENTITY = ("run_id", "episode_id", "source_epoch_id",
                     "scenario_instance_id", "scenario_source_id",
                     "scenario_family_id", "configuration_hash")

@dataclass(frozen=True)
class EpisodeBinding:
    run_id: str
    episode_id: int
    source_epoch_id: str
    scenario_instance_id: str
    scenario_source_id: str
    scenario_family_id: str
    configuration_hash: str

class ExpertEpisodeContract:
    def __init__(self) -> None:
        self.active: EpisodeBinding | None = None
        self.last_event_seq = 0
        self.used_epochs: set[str] = set()

    def apply(self, event: dict[str, Any], *, pending_action: bool) -> EpisodeBinding | None:
        sequence = event.get("event_seq")
        if not isinstance(sequence, int) or sequence != self.last_event_seq + 1:
            raise ValueError("episode event_seq must be consecutive")
        kind = event.get("event")
        if kind not in {"EPISODE_START", "EPISODE_END"}:
            raise ValueError("unsupported episode event")
        if pending_action:
            raise ValueError("episode boundary cannot cross a pending expert action")
        missing = [name for name in REQUIRED_IDENTITY if event.get(name) in (None, "")]
        if missing:
            raise ValueError(f"episode event missing identity: {missing}")
        binding = EpisodeBinding(**{name: event[name] for name in REQUIRED_IDENTITY})
        if kind == "EPISODE_START":
            if self.active is not None:
                raise ValueError("cannot start an episode while another is active")
            if binding.source_epoch_id in self.used_epochs:
                raise ValueError("source_epoch_id cannot be reused after reset")
            self.active = binding
            self.used_epochs.add(binding.source_epoch_id)
        else:
            if self.active != binding:
                raise ValueError("episode end identity differs from active episode")
            self.active = None
        self.last_event_seq = sequence
        return self.active
