#!/usr/bin/env python3
"""Read-only consistency audit for native PyTorch Sim09 H9 configuration."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import yaml
from interface_contract import interface_status


def audit(training: Path, actor: Path) -> dict:
    train = yaml.safe_load(training.read_text())["qbot_tld3_trainer"]["ros__parameters"]
    policy = yaml.safe_load(actor.read_text())["qbot2e_sim09_actor"]["ros__parameters"]
    value = {"trainer_history_length": train.get("history_length"), "actor_history_length": policy.get("history_length"),
             "trainer_observation_topic": train.get("observation_topic"), "actor_observation_topic": policy.get("observation_topic"),
             "actor_command_topic": policy.get("command_topic")}
    interface = interface_status({"interface_id":"native-sim09-h9", "role":"AUTHORITATIVE_H9_BASELINE",
        "history_length": value["trainer_history_length"], "observation_dim":22, "action_dim":2,
        "execution_scope":"UNCHANGED_DEPLOYMENT_INTERFACE"})
    value["status"] = "STATIC_INTERFACE_CONSISTENT" if interface["status"] == "STATIC_INTERFACE_CONSISTENT" and value["actor_history_length"] == 9 else "STATIC_INTERFACE_BLOCKED"
    value["claims_withheld"] = ["checkpoint compatibility", "H18 experiment", "deployment change"]
    return value


def main():
    p=argparse.ArgumentParser(); p.add_argument("--training",type=Path,required=True); p.add_argument("--actor",type=Path,required=True)
    a=p.parse_args(); print(json.dumps(audit(a.training,a.actor),indent=2,sort_keys=True))
if __name__ == "__main__": main()
