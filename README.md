# UR5e Vision-Guided Pick-and-Place in Simulation

A ROS 2 Jazzy system in which a UR5e arm in Gazebo Harmonic picks named retail items from a shelf and places them in a tote. An order arrives on the `/order` topic. A py_trees behaviour tree then finds each item with a wrist-mounted RGB-D camera and a YOLO detector trained on Gazebo images, plans the motions with MoveIt 2, and grasps the item with an OnRobot RG6 two-finger gripper.

- Demo video: [Google Drive](https://drive.google.com/file/d/1yGXdcRqWsL9Wx59GwsWfGY-P1yboxGsM/view?usp=sharing)

## Packages

| Package | Contents |
|---|---|
| `ure5_description` | UR5e on a 0.85 m pedestal, RG6 gripper and wrist RGB-D camera (xacro, meshes) |
| `ure5_gazebo` | Retail store world: shelf, six items with real masses, conveyor and two totes |
| `ure5_moveit_config` | MoveIt 2 config (SRDF with gripper, OMPL + Pilz), planning scene loaded from the world SDF |
| `ure5_interfaces` | `Order.msg`, `OrderStatus.msg`, `DetectItems.srv` |
| `ure5_perception` | YOLO detector node on the wrist camera, dataset generator and training files |
| `ure5_gripper` | `/gripper/grip` service on top of the RG6 position controller |
| `ure5_orchestrator` | Behaviour-tree order orchestrator, ground-truth detector for testing |
| `ure5_bringup` | One-command launch, controller and camera-bridge config |

The upstream Universal Robots packages (`Universal_Robots_ROS2_Driver` and `ur_simulation_gz`, jazzy) are used unmodified and pulled in through `ure5.repos`.

## ROS interfaces

| Name | Type | Description |
|---|---|---|
| `/order` | `ure5_interfaces/msg/Order` | Items to pick (in order) and the destination tote |
| `/order_status` | `ure5_interfaces/msg/OrderStatus` | Progress: ACCEPTED, DETECTING, PICKING, PLACING, ITEM_DONE, ITEM_FAILED, ORDER_DONE |
| `/detect_items` | `ure5_interfaces/srv/DetectItems` | Item names in; found flag, centre pose in `world` and size out |
| `/gripper/grip` | `std_srvs/srv/SetBool` | `true` closes, `false` opens; fails if nothing is grasped |
| `/wrist_camera/color/image_raw`, `/wrist_camera/depth/image_raw`, `/wrist_camera/camera_info` | `sensor_msgs` | Wrist camera, bridged from Gazebo |
| `/perception/annotated_image` | `sensor_msgs/msg/Image` | Last detection frame with boxes |

Items: `coke_can`, `cracker_box`, `mustard_bottle`, `potted_meat_can`, `coffee_jar`, `lotion_bottle`. Totes: `tote_1` (default), `tote_2`.

## Setup

Requirements: Ubuntu 24.04, ROS 2 Jazzy, 8 GB RAM or more. No GPU is needed.

```bash
sudo apt install python3-vcstool python3-rosdep python3-colcon-common-extensions
source /opt/ros/jazzy/setup.bash

git clone https://github.com/Choudhary-Umesh/ure5_manipulator.git ure5 && cd ure5
vcs import src < ure5.repos
rosdep update
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash

# YOLO runtime (CPU), in its own virtual environment
python3 -m venv --system-site-packages ~/yolo_venv
~/yolo_venv/bin/pip install ultralytics
```

## Run

```bash
# Gazebo, robot, controllers, camera bridge, gripper, MoveIt, RViz, YOLO detector and orchestrator
ros2 launch ure5_bringup sim.launch.py detector:=yolo
```

In a second terminal (after `source install/setup.bash`), send an order and follow its progress:

```bash
ros2 topic pub --once /order ure5_interfaces/msg/Order \
  "{order_id: 'demo', items: ['coke_can', 'cracker_box'], tote: 'tote_2'}"
ros2 topic echo /order_status
```

Launch arguments:

| Argument | Default | Description |
|---|---|---|
| `detector` | `ground_truth` | `yolo` (trained model), `ground_truth` (Gazebo's true poses, for testing) or `none` |
| `gazebo_gui` | `true` | `false` runs Gazebo headless |
| `launch_rviz` | `true` | `false` skips RViz |
| `orchestrator` | `true` | `false` leaves out the orchestrator |
| `yolo_python` | `~/yolo_venv/bin/python` | Python interpreter with ultralytics |

Before relaunching, make sure no old Gazebo server is still running (`pkill -f "[g]z sim"`).

## Retraining the detector

The trained model is included (`src/ure5_perception/models/items_yolo26n.pt`). To regenerate the dataset (auto-labelled renders from a headless Gazebo) and retrain:

```bash
python3 src/ure5_perception/training/gen_dataset.py --scenes 1500
cd src/ure5_perception/training
~/yolo_venv/bin/yolo detect train model=yolo26n.pt data=dataset/data.yaml epochs=100 imgsz=640 batch=32
```

## Model credits

The shelf, conveyor and item models come from Gazebo Fuel, the YCB object set and Google Scanned Objects (CC-BY 4.0). The RG6 meshes come from [rg6_gripper_description](https://github.com/Zhengxuez/rg6_gripper_description). Sources and changes are listed in [src/ure5_gazebo/README.md](src/ure5_gazebo/README.md).
