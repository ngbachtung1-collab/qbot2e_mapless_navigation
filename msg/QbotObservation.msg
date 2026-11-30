# Current local-navigation observation produced at a configurable rate (15 Hz in simulation_09).
# Vector ordering is fixed:
#   [0:18]  normalized depth clearances from image left to image right
#   [18]    normalized goal distance
#   [19]    normalized goal-relative angle
#   [20]    normalized current linear velocity
#   [21]    normalized current angular velocity

std_msgs/Header header

float32[18] depth_sectors

float32 goal_distance_m
float32 goal_distance_normalized

float32 goal_angle_rad
float32 goal_angle_normalized

float32 linear_velocity_mps
float32 linear_velocity_normalized

float32 angular_velocity_radps
float32 angular_velocity_normalized

float32[22] vector
