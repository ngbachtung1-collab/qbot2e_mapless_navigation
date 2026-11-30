"""Keep an episode's live transitions out of replay until confirmation."""
from __future__ import annotations

from typing import Any

from terminal_confirmation import TerminalConfirmationGate


class EpisodeQuarantine:
    """Stage contiguous episode transitions for later admission or inspection.

    The caller owns durable storage for failed episodes. This object does not
    mutate replay, optimizer state, or the terminal confirmation gate.
    """

    def __init__(self, episode_id: int):
        if type(episode_id) is not int or episode_id < 1:
            raise ValueError("episode_id must be a positive integer")
        self.episode_id = episode_id
        self._transitions: list[Any] = []
        self._closed = False

    def stage(self, transition: Any) -> None:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        if transition.episode_id != self.episode_id:
            raise ValueError("transition belongs to another episode")
        if transition.step_index != len(self._transitions):
            raise ValueError("episode transitions must be contiguous from step zero")
        transition.validate()
        self._transitions.append(transition)

    def admit(self, gate: TerminalConfirmationGate) -> tuple[Any, ...]:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        if gate.episode_id != self.episode_id or gate.admitted_outcome is None:
            raise ValueError("episode terminal handshake is not confirmed")
        if not self._transitions:
            raise ValueError("cannot admit an empty episode")
        expected = {"GOAL": "success", "COLLISION": "collision", "TIMEOUT": "timeout"}
        if self._transitions[-1].outcome != expected[gate.admitted_outcome]:
            raise ValueError("terminal transition disagrees with confirmed outcome")
        if any(t.outcome != "running" for t in self._transitions[:-1]):
            raise ValueError("episode contains an earlier terminal transition")
        self._closed = True
        return tuple(self._transitions)

    def quarantine_for_inspection(self) -> tuple[Any, ...]:
        if self._closed:
            raise RuntimeError("episode quarantine is closed")
        self._closed = True
        return tuple(self._transitions)
