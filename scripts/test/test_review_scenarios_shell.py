"""Scenario review modes route commands without starting real previews."""
import json
import os
from pathlib import Path
import pty
import re
import shutil
import subprocess

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "review_scenarios.sh"


@pytest.fixture
def sandbox(tmp_path):
    root = tmp_path / "project"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    command = scripts / SOURCE.name
    shutil.copy2(SOURCE, command)
    fake = root / "fake_python"
    fake.write_text('#!/usr/bin/python3\nimport json,sys\nprint("CALL "+json.dumps(sys.argv[1:]))\n')
    fake.chmod(0o755)
    command.write_text(command.read_text().replace('/home/tung/.venv/bin/python', str(fake)))
    (root / "install").mkdir()
    (root / "install/setup.bash").write_text('python3() { "$QBOT_FAKE_PYTHON" "$@"; }\n')
    fake_bin = root / "bin"
    fake_bin.mkdir()
    shutil.copy2(fake, fake_bin / "python3")
    env = os.environ.copy()
    env.update(QBOT_FAKE_PYTHON=str(fake), PATH=str(fake_bin) + os.pathsep + env["PATH"])
    return command, env


def run(sandbox, mode, *args, inputs="", tty=False):
    command, env = sandbox
    argv = [str(command), mode, *args]
    if tty:
        master, slave = pty.openpty()
        process = subprocess.Popen(argv, env=env, stdin=slave, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True)
        os.close(slave)
        try:
            os.write(master, inputs.encode())
            stdout, stderr = process.communicate(timeout=15)
        finally:
            os.close(master)
        return process.returncode, stdout, stderr
    result = subprocess.run(argv, env=env, input=inputs, capture_output=True,
                            text=True, timeout=15)
    return result.returncode, result.stdout, result.stderr


def calls(stdout):
    return [json.loads(match) for match in re.findall(r"CALL (\[[^\n]*\])", stdout)]


@pytest.mark.parametrize("mode,operator", [
    ("active", "active_pool_review_operator.py"),
    ("training", "review_training_pool_operator.py"),
    ("validation", "scenario_design.py"),
])
def test_direct_mode_preserves_operator_and_arguments(sandbox, mode, operator):
    status, stdout, stderr = run(sandbox, mode, "status", "value with space")
    assert status == 0, stderr
    result = calls(stdout)
    assert len(result) == 1 and result[0][0].endswith(operator)
    assert result[0][1:] == (["manage-pools", "status", "value with space"]
                              if mode == "validation" else ["status", "value with space"])


def test_training_noninteractive_opens_preview_and_displays_help(sandbox):
    status, stdout, stderr = run(sandbox, "training")
    assert status == 0, stderr
    assert [item[-1] for item in calls(stdout)] == ["ensure-preview", "help"]


def test_active_loop_keeps_status_preview_and_stop(sandbox):
    status, stdout, stderr = run(sandbox, "active", inputs="status\nquit\n")
    assert status == 0, stderr
    assert [item[-1] for item in calls(stdout)] == ["status", "preview", "status", "stop"]


def test_validation_loop_keeps_review_preview_and_stop(sandbox):
    status, stdout, stderr = run(sandbox, "validation", inputs="status\npreview\nquit\n")
    assert status == 0, stderr
    assert [item[-1] for item in calls(stdout)] == ["review", "status", "review", "stop"]
    assert all(item[1] == "manage-pools" for item in calls(stdout))


def test_training_interactive_loop_keeps_preview_and_stop(sandbox):
    status, stdout, stderr = run(sandbox, "training", inputs="status\nquit\n", tty=True)
    assert status == 0, stderr
    assert [item[-1] for item in calls(stdout)] == ["status", "ensure-preview", "status", "stop"]
