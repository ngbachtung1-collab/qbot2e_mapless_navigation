#!/usr/bin/env python3
"""ROS controller entry point."""
from core.controllers import (
    SECTOR_COUNT,
    CAMERA_HFOV_RAD,
    DEPTH_NEAR_M,
    DEPTH_FAR_M,
    OBSTACLE_INFLUENCE_M,
    GOAL_THRESHOLD_M,
    FORCE_EPSILON,
    K_ATT,
    K_REP,
    K_OMEGA,
    V_MAX_MPS,
    W_MAX_RADPS,
    APFResult,
    clamp,
    reconstruct_depths,
    sector_angle_rad,
    compute_apf_command,
    APFController,
    apf_main as main,
)

if __name__ == "__main__":
    import sys
    main(sys.argv)
