#!/usr/bin/env python3
"""ROS entry point for the episode manager."""
from core.episode_manager import TLD3EpisodeManager, clamp, yaw_from_quaternion, main

if __name__ == "__main__":
    main()
