#!/usr/bin/env python3
"""ROS process entry point."""
from core.expert_collection import ExpertTransitionRecorder, parse_step_result, recorder_main

if __name__ == "__main__":
    recorder_main()
