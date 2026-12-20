#!/usr/bin/env bash
# Source ROS, then run whatever command was given.
source /opt/ros/${ROS_DISTRO:-jazzy}/setup.bash
[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
exec "$@"
