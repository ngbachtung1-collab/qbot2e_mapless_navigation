import json
import time
from types import SimpleNamespace

from std_msgs.msg import String
from sim09_expert_step_authority_node import Sim09ExpertStepAuthorityNode
from autonomous_exploration_controller import AutonomousExplorationController
from expert_episode_lifecycle_node import ExpertEpisodeLifecycleNode


def test_missing_successor_publishes_integrity_failure_and_stops_controller():
    sent=[]; stopped=[]
    authority=SimpleNamespace(
        _pending_started_ns=time.monotonic_ns()-2_000_000_000,
        _integrity_failure_published=False,
        _active_episode={'run_id':'run','episode_id':1},
        _safety_publisher=SimpleNamespace(publish=lambda m:sent.append(m.data)),
        get_parameter=lambda name:SimpleNamespace(value=1.0),
        get_logger=lambda:SimpleNamespace(error=lambda msg:None))
    Sim09ExpertStepAuthorityNode._wait_for_successor_evidence(authority)
    assert json.loads(sent[0])['terminal_reason']=='ERROR'
    controller=SimpleNamespace(_active=True,_terminal=False,_waiting=True,_run_id='run',_episode_id=1,
        _pending_request={'sequence':1},_publish_stop=lambda:stopped.append(True),
        get_logger=lambda:SimpleNamespace(warning=lambda msg:None,error=lambda msg:None))
    message=String();message.data=sent[0]
    AutonomousExplorationController._on_safety_event(controller,message)
    assert stopped and controller._terminal and not controller._waiting


def test_integrity_failure_receipt_cannot_be_mistaken_for_collision():
    receipts=[]
    lifecycle=SimpleNamespace(_active={'run_id':'run','episode_id':1},
        _goal_fallback=SimpleNamespace(last_closed_step_id=3),_finish=lambda row:receipts.append(row))
    ExpertEpisodeLifecycleNode._finish_integrity_failure(lifecycle,'MISSING_SYNCHRONIZED_SUCCESSOR_OR_LASER')
    assert receipts[0]['terminal_evidence']=='DATA_INTEGRITY_FAILURE'
    assert not receipts[0]['terminated'] and not receipts[0]['truncated']
    assert receipts[0]['terminal_reason']=='OTHER'
