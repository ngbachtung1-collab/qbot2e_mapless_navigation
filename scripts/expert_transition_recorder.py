#!/usr/bin/env python3
"""Shared entry point for the three expert ROS processes."""
from pathlib import Path
import sys

from core.expert_collection import (
    ExpertEpisodeLifecycleNode,
    ExpertTransitionRecorder,
    GoalObservationFallback,
    Sim09ExpertStepAuthorityNode,
    authority_main,
    boundary_collision_reason,
    lifecycle_main,
    parse_step_result,
    recorder_main,
)


if __name__ == "__main__":
    command = Path(sys.argv[0]).name
    if sys.argv[1:2] == ["--authority"]:
        del sys.argv[1]
        authority_main()
    elif sys.argv[1:2] == ["--lifecycle"]:
        del sys.argv[1]
        lifecycle_main()
    elif command == "sim09_expert_step_authority_node.py":
        authority_main()
    elif command == "expert_episode_lifecycle_node.py":
        lifecycle_main()
    else:
        recorder_main()
