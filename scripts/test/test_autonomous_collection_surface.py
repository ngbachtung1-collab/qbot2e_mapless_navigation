from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_autonomous_session_reuses_handler_and_has_no_trainer():
    launch = (ROOT / "launch/lab_qbot2e_autonomous_session.launch.py").read_text()
    assert "lab_qbot2e_handler_readiness_smoke.launch.py" in launch
    assert '"collection_controller_source": "FREE_EXPLORE"' in launch
    assert '"collection_phase": "AUTONOMOUS_EXPLORATION"' in launch
    assert "tld3_train_node" not in launch
    assert 'executable="tld3_train_node_sim09.py"' not in launch
    assert 'controller_start_delay_s' in launch


def test_autonomous_host_uses_existing_collection_session_manager():
    host = (ROOT / "scripts/autonomous_collection.py").read_text()
    assert "CollectionSessionManager" in host
    assert 'purpose="FREE_EXPLORE"' in host
    assert "selector_config_id=args.selector_config_id" in host


def test_autonomous_controller_uses_shared_sim09_policy():
    controller = (ROOT / "scripts/autonomous_collection.py").read_text()
    assert "HeldRandomExplorationPolicy" in controller
    assert "create_publisher(Twist, \"/cmd_vel\"" in controller
    assert "torch" not in controller


def test_shared_autonomous_command_exposes_host_and_operator_modes():
    import subprocess
    import sys

    command = ROOT / "scripts/autonomous_collection.py"
    host = subprocess.run([sys.executable, str(command), "--host", "--help"],
                          check=True, capture_output=True, text=True)
    operator = subprocess.run([sys.executable, str(command), "--help"],
                              check=True, capture_output=True, text=True)
    assert "--max-episodes" in host.stdout and "--artifact-root" in host.stdout
    assert "--status" in operator.stdout and "--scenario-manifest" in operator.stdout
