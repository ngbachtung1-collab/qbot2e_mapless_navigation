from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.autonomous_collection import (encode_action, encode_request,
                                        parse_action, parse_request)


class AutonomousActionContractTest(unittest.TestCase):
    def test_round_trip_preserves_rng_provenance(self):
        row = parse_action(encode_action(
            sequence=2, request_sequence=7, tick_start_ns=200,
            observation_source_stamp_ns=100,
            normalized_action=[0.5, 0.25], command_v_mps=0.25,
            command_omega_radps=0.3925, seed=9, draw_index=4))
        self.assertEqual((row["seed"], row["draw_index"]), (9, 4))

    def test_rejects_reverse_motion(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            encode_action(sequence=1, request_sequence=1, tick_start_ns=2,
                          observation_source_stamp_ns=1,
                          normalized_action=[-0.1, 0.0],
                          command_v_mps=-0.05, command_omega_radps=0.0,
                          seed=1, draw_index=0)

    def test_request_round_trip_is_strict(self):
        request = parse_request(encode_request(
            sequence=4, observation_source_stamp_ns=123,
            goal_angle_normalized=-0.25))
        self.assertEqual(request["observation_source_stamp_ns"], 123)
        with self.assertRaisesRegex(ValueError, "unknown"):
            parse_request(encode_request(
                sequence=4, observation_source_stamp_ns=123,
                goal_angle_normalized=-0.25)[:-1] + ',"extra":1}')


if __name__ == "__main__":
    unittest.main()
