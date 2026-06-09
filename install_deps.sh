#!/bin/bash
# ──────────────────────────────────────────────────────────────────────────────
# install_deps.sh — Install all external dependencies for robocon_qbotix
# Run once on a fresh Jetson (Ubuntu 22.04 + ROS 2 Humble) before colcon build.
# ──────────────────────────────────────────────────────────────────────────────
set -e

ROS_DISTRO=${ROS_DISTRO:-humble}
echo "[install_deps] ROS_DISTRO=$ROS_DISTRO"

# ── APT packages ──────────────────────────────────────────────────────────────
sudo apt-get update
sudo apt-get install -y \
    ros-${ROS_DISTRO}-robot-localization \
    ros-${ROS_DISTRO}-robot-state-publisher \
    ros-${ROS_DISTRO}-xacro \
    ros-${ROS_DISTRO}-rviz2 \
    ros-${ROS_DISTRO}-cv-bridge \
    ros-${ROS_DISTRO}-image-transport \
    python3-pip

# ── Python packages ───────────────────────────────────────────────────────────
pip3 install ultralytics opencv-python-headless numpy

# ── ZED ROS 2 wrapper ─────────────────────────────────────────────────────────
# The ZED SDK and wrapper are NOT bundled in this repo — install separately:
#   1. Download ZED SDK from https://www.stereolabs.com/developers/release/
#   2. Clone the wrapper into your workspace:
#        cd ~/robocon_qbotix/src
#        git clone --recurse-submodules https://github.com/stereolabs/zed-ros2-wrapper.git
#        git clone https://github.com/stereolabs/zed-ros2-interfaces.git
#   3. Re-run: colcon build --symlink-install

# ── micro-ROS (for firmware flashing) ────────────────────────────────────────
# The firmware in src/martial_club/firmware/ targets an ESP32/Arduino with
# micro-ROS. To flash:
#   - Install Arduino IDE + micro_ros_arduino library
#   - Open firmware/combined/combined.ino or firmware/martial_club/complete.cpp
#   - Board: ESP32 Dev Module, upload via USB

echo "[install_deps] Done. Run: cd ~/robocon_qbotix && colcon build --symlink-install"
