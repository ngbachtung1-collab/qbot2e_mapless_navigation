from dataclasses import dataclass

import pytest

from terminal_confirmation import ReceiptConfirmation, TerminalConfirmationGate, TerminalNotice
from terminal_episode_quarantine import EpisodeQuarantine


@dataclass
class Transition:
    episode_id: int
    step_index: int
    outcome: str

    def validate(self):
        pass


def confirmed_gate(outcome="GOAL"):
    gate = TerminalConfirmationGate(episode_id=8, scenario_instance_id="scene",
                                    receiver_id="trainer", producer_id="source", deadline=10)
    receipt = gate.receive(TerminalNotice("event", 8, "scene", outcome, "source:1"), now=1)
    gate.confirm(ReceiptConfirmation(receipt, "source"), now=2)
    return gate


def test_only_confirmed_episode_can_be_admitted_in_order():
    quarantine = EpisodeQuarantine(8)
    first = Transition(8, 0, "running")
    last = Transition(8, 1, "success")
    quarantine.stage(first)
    quarantine.stage(last)
    pending = TerminalConfirmationGate(episode_id=8, scenario_instance_id="scene",
                                       receiver_id="trainer", producer_id="source", deadline=10)
    with pytest.raises(ValueError):
        quarantine.admit(pending)
    assert quarantine.admit(confirmed_gate()) == (first, last)
    with pytest.raises(RuntimeError):
        quarantine.stage(Transition(8, 2, "running"))


def test_failed_episode_stays_available_for_inspection_and_cannot_be_admitted():
    quarantine = EpisodeQuarantine(8)
    transition = Transition(8, 0, "collision")
    quarantine.stage(transition)
    assert quarantine.quarantine_for_inspection() == (transition,)
    with pytest.raises(RuntimeError):
        quarantine.admit(confirmed_gate("COLLISION"))


def test_quarantine_rejects_missing_steps_and_disagreement():
    quarantine = EpisodeQuarantine(8)
    with pytest.raises(ValueError):
        quarantine.stage(Transition(8, 1, "running"))
    with pytest.raises(ValueError):
        quarantine.stage(Transition(9, 0, "running"))
    quarantine.stage(Transition(8, 0, "timeout"))
    with pytest.raises(ValueError):
        quarantine.admit(confirmed_gate("GOAL"))


def test_real_h9_replay_cannot_sample_unconfirmed_episode():
    import numpy as np
    from core.replay_buffer import OnlineSequenceReplayBuffer
    from tld3_training_core import Transition as RealTransition

    replay = OnlineSequenceReplayBuffer(64, seed=1)
    quarantine = EpisodeQuarantine(8)
    for step in range(12):
        state = np.full(22, step, dtype=np.float32)
        quarantine.stage(RealTransition(
            state, np.zeros(2, dtype=np.float32), 0.0, state + 1,
            step == 11, "success" if step == 11 else "running",
            8, "S001", "OPEN_GOAL_APPROACH", step,
        ))
    assert len(replay) == 0
    assert replay.valid_window_count(9) == 0
    for transition in quarantine.admit(confirmed_gate()):
        replay.add(transition)
    assert len(replay) == 12
    assert replay.valid_window_count(9) == 4
    batch = replay.sample(8, 9)
    for sequence in batch["state_sequence"]:
        np.testing.assert_array_equal(np.diff(sequence[:, 0]), np.ones(8))


def test_unverified_episode_is_persisted_without_pickle_or_replay_admission(tmp_path):
    import json
    import numpy as np
    from terminal_inspection import save_unverified_episode
    from tld3_training_core import Transition as RealTransition

    state = np.zeros(22, dtype=np.float32)
    transition = RealTransition(state, np.zeros(2, np.float32), -20.0, state,
                                True, "collision", 8, "S001", "OPEN_GOAL_APPROACH", 0)
    path = save_unverified_episode(tmp_path, metadata={"reason": "receipt timeout"}, transitions=(transition,))
    metadata = json.loads((path / "inspection.json").read_text())
    assert metadata["status"] == "UNVERIFIED_NOT_ADMITTED"
    assert metadata["transition_count"] == 1
    with np.load(path / "transitions.npz", allow_pickle=False) as saved:
        assert saved["outcome"].tolist() == ["collision"]
        assert saved["state"].shape == (1, 22)
