# robocon_qbotix — Robocon 2026 Martial Club

**Part 1 of 3** — Navigation · Vision · Brain FSM · Embedded Firmware

> This workspace contains the active robot software for **Qboix**'s Robocon 2026 Martial Club challenge.  
> Parts 2 and 3 (arm control, secondary systems) will be added as separate packages in `src/`.

---

## Repository Structure

```
robocon_qbotix/
├── src/
│   ├── martial_club/          # Part 1 — all active robot software
│   │   ├── martial_club/      # Python nodes
│   │   │   ├── drive_fsm_v3.py       # Mission brain FSM (active)
│   │   │   ├── vis_done.py           # Visual-servo completion node
│   │   │   ├── odom_navigator.py     # Odometry navigator (DriveBlind/TurnBlind)
│   │   │   ├── symbol_detector.py    # YOLO symbol detector (PyTorch)
│   │   │   └── symbol_detector_trt.py# YOLO symbol detector (TensorRT — Jetson)
│   │   ├── config/
│   │   │   ├── ekf.yaml              # robot_localization EKF (ZED VIO + IMU)
│   │   │   ├── zed_override.yaml     # ZED wrapper parameter overrides
│   │   │   └── navigation_config.rviz
│   │   ├── launch/
│   │   │   └── navigation.launch.py  # Main launch: ZED + EKF + navigator + vision
│   │   ├── urdf/
│   │   │   └── robot.urdf.xacro      # Robot TF tree (Jetson + ZED 2i)
│   │   ├── Models/
│   │   │   ├── updated.pt            # YOLO model weights (PyTorch)
│   │   │   └── updated.engine        # TensorRT FP16 engine (Jetson Orin)
│   │   └── firmware/
│   │       ├── combined/
│   │       │   └── combined.ino      # Unified micro-ROS firmware (drive+arm+sensors)
│   │       └── martial_club/
│   │           ├── complete.cpp      # Martial Club specific firmware
│   │           └── complete_sen.cpp  # Martial Club firmware with sensor integration
│   └── qbotix_msgs/           # Shared ROS 2 interfaces (actions + services)
│       ├── action/
│       │   ├── DriveBlind.action
│       │   ├── TurnBlind.action
│       │   └── VisualServo.action
│       └── srv/
│           └── SetVisionMode.srv
├── install_deps.sh            # One-shot dependency installer
└── .gitignore
```

---

## System Architecture (Part 1)

```
ZED 2i Camera
  ├── /zed/zed_node/odom  ──────────────┐
  └── /zed/zed_node/imu/data ────────── EKF (robot_localization)
                                          │ /odometry/filtered
                                          ▼
                                    odom_navigator  ◄── DriveBlind / TurnBlind actions
                                          │ /cmd_vel
                                          ▼
                                    micro-ROS firmware (ESP32)
                                          │ /cmd_vel, arm_command, /kfs_arm_cmd
                                          │
ZED RGB + Depth ──► symbol_detector ──► /vision/target_point
                                          ▼
                                    drive_fsm_v3  (mission brain)
                                          │
                                    SetVisionMode srv
```

### ROS 2 Topics — Integration Points for Parts 2 & 3

| Topic / Service | Direction | Type | Description |
|---|---|---|---|
| `/cmd_vel` | → firmware | `geometry_msgs/Twist` | Wheel velocity commands |
| `arm_command` | → firmware | `std_msgs/Float32MultiArray` | Spear arm control |
| `/kfs_arm_cmd` | → firmware | `std_msgs/Float64MultiArray` | KFS arm joints |
| `arm_status` | ← firmware | `std_msgs/UInt8` | Arm done ACK |
| `proximity_sensor` | ← firmware | `std_msgs/Bool` | Object detected |
| `/vision/target_point` | ← vision | `geometry_msgs/PointStamped` | Target 3-D position |
| `SetVisionMode` | srv | `qbotix_msgs/SetVisionMode` | Enable/disable detection |
| `/odometry/filtered` | ← EKF | `nav_msgs/Odometry` | Fused pose estimate |

---

## Quick Start

### 1. Install dependencies
```bash
cd ~/robocon_qbotix
chmod +x install_deps.sh && ./install_deps.sh
```

### 2. Add ZED wrapper (external — not bundled)
```bash
cd ~/robocon_qbotix/src
git clone --recurse-submodules https://github.com/stereolabs/zed-ros2-wrapper.git
git clone https://github.com/stereolabs/zed-ros2-interfaces.git
```

### 3. Build
```bash
cd ~/robocon_qbotix
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

### 4. Launch the system
```bash
# Full stack: ZED + EKF + navigator + vision
ros2 launch martial_club navigation.launch.py

# In a second terminal — run the mission brain
ros2 run martial_club drive_fsm_v3
# OR the visual-servo completion node
ros2 run martial_club final_vis
```

### 5. TensorRT vision (Jetson only — faster)
```bash
ros2 run martial_club symbol_detector_trt
```

---

## Firmware

Flash `firmware/combined/combined.ino` via **Arduino IDE** to the ESP32:
- Board: ESP32 Dev Module  
- Library: `micro_ros_arduino`  
- After flash: start micro-ROS agent → `ros2 run micro_ros_agent micro_ros_agent serial --dev /dev/ttyUSB0`

---

## Adding Parts 2 & 3

Create a new ROS 2 package under `src/` and add it to this same workspace:
```bash
cd ~/robocon_qbotix/src
ros2 pkg create part2_arm --build-type ament_python --dependencies rclpy qbotix_msgs
# or copy your package directly here
```
All packages share the `qbotix_msgs` interfaces already in `src/qbotix_msgs`.

---

## Hardware
- **Compute**: NVIDIA Jetson Orin NX  
- **Camera**: ZED 2i (VIO odometry + depth)  
- **MCU**: ESP32 running micro-ROS  
- **Drive**: Tracked chassis, differential PWM  
- **Arms**: Spear arm (servo+stepper+relay) + KFS arm (2×stepper + 3×servo)
