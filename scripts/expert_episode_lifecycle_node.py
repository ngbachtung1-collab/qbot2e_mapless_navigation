#!/usr/bin/env python3
"""ROS process entry point."""
from core.expert_collection import GoalObservationFallback, ExpertEpisodeLifecycleNode, lifecycle_main

if __name__ == "__main__":
    lifecycle_main()
