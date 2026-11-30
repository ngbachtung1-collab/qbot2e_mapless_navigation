import pytest

from terminal_confirmation import (
    ReceiptConfirmation, TerminalConfirmationGate, TerminalNotice, TerminalNoticeProducer,
    TerminalReceipt,
)


def gate():
    return TerminalConfirmationGate(episode_id=4, scenario_instance_id="scene-a",
                                    receiver_id="trainer", producer_id="gazebo-evidence",
                                    deadline=10.0)


@pytest.mark.parametrize("outcome", ["GOAL", "COLLISION", "TIMEOUT"])
def test_scene_is_admitted_only_after_matching_round_trip(outcome):
    g = gate()
    notice = TerminalNotice("event-1", 4, "scene-a", outcome, "evidence-1")
    receipt = g.receive(notice, now=1.0)
    assert g.admitted_outcome is None
    assert g.receive(notice, now=2.0) == receipt
    g.confirm(ReceiptConfirmation(receipt, "gazebo-evidence"), now=3.0)
    assert g.admitted_outcome == outcome


def test_old_episode_wrong_receipt_and_conflicting_notice_are_rejected():
    g = gate()
    with pytest.raises(ValueError):
        g.receive(TerminalNotice("old", 3, "scene-a", "GOAL", "evidence"), now=1)
    notice = TerminalNotice("event-1", 4, "scene-a", "GOAL", "evidence")
    receipt = g.receive(notice, now=2)
    with pytest.raises(ValueError):
        g.receive(TerminalNotice("event-2", 4, "scene-a", "COLLISION", "evidence"), now=3)
    with pytest.raises(ValueError):
        g.confirm(ReceiptConfirmation(TerminalReceipt(notice, "other"), "gazebo-evidence"), now=4)
    with pytest.raises(ValueError):
        g.confirm(ReceiptConfirmation(receipt, "other"), now=4)
    assert g.admitted_outcome is None


def test_late_or_failed_handshake_cannot_admit_scene():
    g = gate()
    notice = TerminalNotice("event-1", 4, "scene-a", "TIMEOUT", "evidence")
    receipt = g.receive(notice, now=1)
    with pytest.raises(TimeoutError):
        g.confirm(ReceiptConfirmation(receipt, "gazebo-evidence"), now=11)
    assert g.admitted_outcome is None
    with pytest.raises(TimeoutError):
        g.confirm(ReceiptConfirmation(receipt, "gazebo-evidence"), now=2)


def test_lost_notice_or_confirmation_can_be_retried_without_new_identity():
    notice = TerminalNotice("event-1", 4, "scene-a", "GOAL", "gazebo-pose:1")
    producer = TerminalNoticeProducer(notice, producer_id="gazebo-evidence",
                                      receiver_id="trainer", deadline=10)
    g = gate()
    assert producer.retry_message(now=1) == notice
    receipt = g.receive(producer.retry_message(now=2), now=2)
    confirmation = producer.receive_receipt(receipt, now=3)
    assert producer.retry_message(now=4) == confirmation
    assert g.admitted_outcome is None
    g.confirm(producer.retry_message(now=5), now=5)
    assert g.admitted_outcome == "GOAL"


def test_producer_rejects_receipt_for_other_event_and_expiry():
    notice = TerminalNotice("event-1", 4, "scene-a", "COLLISION", "contact:1")
    producer = TerminalNoticeProducer(notice, producer_id="gazebo-evidence",
                                      receiver_id="trainer", deadline=10)
    other = TerminalNotice("event-2", 4, "scene-a", "COLLISION", "contact:1")
    with pytest.raises(ValueError):
        producer.receive_receipt(TerminalReceipt(other, "trainer"), now=1)
    with pytest.raises(TimeoutError):
        producer.retry_message(now=11)
