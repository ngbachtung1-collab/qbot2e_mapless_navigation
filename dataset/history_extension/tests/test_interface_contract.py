#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interface_contract import interface_status, validate_sim09_history_interface


def interface(**overrides):
    value = {
        "interface_id": "sim09-h9",
        "role": "AUTHORITATIVE_H9_BASELINE",
        "history_length": 9,
        "observation_dim": 22,
        "action_dim": 2,
        "execution_scope": "UNCHANGED_DEPLOYMENT_INTERFACE",
    }
    value.update(overrides)
    return value


class InterfaceContractTests(unittest.TestCase):
    def test_h9_baseline_preserves_existing_deployment_interface(self):
        result = interface_status(interface())
        self.assertEqual(result["status"], "STATIC_INTERFACE_CONSISTENT")
        self.assertFalse(result["checkpoint_loaded"])
        self.assertFalse(result["deployment_changed"])

    def test_h18_is_limited_to_controlled_experiment_scope(self):
        result = interface_status(interface(
            interface_id="sim09-h18", role="CONTROLLED_H18_CANDIDATE", history_length=18,
            execution_scope="OFFLINE_CONTROLLED_EXPERIMENT",
        ))
        self.assertEqual(result["status"], "STATIC_INTERFACE_CONSISTENT")
        self.assertFalse(result["experiment_run"])

    def test_generic_h6_cannot_be_recast_as_sim09_h9(self):
        codes = {item.code for item in validate_sim09_history_interface(interface(history_length=6))}
        self.assertIn("AUTHORITATIVE_H9_REQUIRED", codes)

    def test_h18_cannot_change_deployment_path(self):
        codes = {item.code for item in validate_sim09_history_interface(interface(
            role="CONTROLLED_H18_CANDIDATE", history_length=18, execution_scope="DEPLOYMENT"
        ))}
        self.assertIn("H18_SCOPE_RESTRICTED", codes)


if __name__ == "__main__":
    unittest.main()
