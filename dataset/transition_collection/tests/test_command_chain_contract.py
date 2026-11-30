#!/usr/bin/env python3
import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from command_chain_contract import command_chain_status, validate_command_chain


def binding(**overrides):
    value = {
        "binding_status": "VERIFIED", "controller_id": "gazebo-gui-teleop", "command_topic": "/cmd_vel",
        "command_timestamp_clock": "sim_clock", "executed_command_reference": "twist-1",
        "velocity_source_id": "observation-velocity", "velocity_timestamp_clock": "sim_clock",
        "measured_velocity_reference": "velocity-1", "independent_velocity_source": True,
        "additional_command_publishers": [],
    }
    value.update(overrides)
    return value


class CommandChainContractTests(unittest.TestCase):
    def test_one_bound_chain_is_static_ready_without_publish(self):
        result = command_chain_status(binding())
        self.assertEqual(result["status"], "COMMAND_CHAIN_READY")
        self.assertFalse(result["command_published"])

    def test_competing_publishers_are_rejected(self):
        codes = {item.code for item in validate_command_chain(binding(additional_command_publishers=["actor-node"]))}
        self.assertIn("COMPETING_COMMAND_AUTHORITY", codes)

    def test_measurement_must_be_independent_and_same_clock(self):
        codes = {item.code for item in validate_command_chain(binding(
            independent_velocity_source=False, velocity_timestamp_clock="wall_clock"
        ))}
        self.assertIn("VELOCITY_NOT_INDEPENDENT", codes)
        self.assertIn("COMMAND_VELOCITY_CLOCK_MISMATCH", codes)

    def test_unbound_source_is_not_ready(self):
        self.assertEqual(command_chain_status(binding(binding_status="UNRESOLVED"))["status"], "COMMAND_CHAIN_BLOCKED")


if __name__ == "__main__":
    unittest.main()
