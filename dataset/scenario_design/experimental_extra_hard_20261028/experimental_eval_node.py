#!/usr/bin/env python3
"""Run the existing Sim09 evaluator with an isolated experimental protocol."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import scenario_handler_runtime
scenario_handler_runtime.PRIMARY_FAMILIES.add("EXPERIMENTAL_OBSTACLE_AVOIDANCE")
import experimental_eval_contract as contract
import tld3_eval_node_sim09 as evaluator
evaluator.load_validation_protocol = contract.load_validation_protocol
evaluator.select_validation_case = contract.select_validation_case

if __name__ == "__main__":
    evaluator.main()
