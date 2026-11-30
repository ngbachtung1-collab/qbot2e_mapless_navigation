#!/usr/bin/env python3
"""ROS process entry point."""
from core.expert_collection import Sim09ExpertStepAuthorityNode, boundary_collision_reason, authority_main

if __name__ == "__main__":
    authority_main()
