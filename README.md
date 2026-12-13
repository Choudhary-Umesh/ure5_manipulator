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
| `ure5_isaac` | Optional Isaac Sim backend: scene builder (robot, world, camera, in-process ros2_control), launch |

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

## Setup (once)

Requirements: Ubuntu 24.04 (amd64 or arm64), [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) (`ros-jazzy-desktop`), 8 GB RAM or more, about 10 GB free disk. No GPU is needed.

```bash
sudo apt update
sudo apt install -y python3-vcstool python3-rosdep python3-colcon-common-extensions python3-venv git
source /opt/ros/jazzy/setup.bash

# rosdep: run "sudo rosdep init" only if it was never run on this machine
[ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || sudo rosdep init
rosdep update

git clone https://github.com/Choudhary-Umesh/ure5_manipulator.git ~/ure5
cd ~/ure5
vcs import src < ure5.repos
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
```

The first build compiles the upstream Universal Robots packages too and takes 10 to 20 minutes.

YOLO runtime (CPU), in its own virtual environment. The versions are pinned in `requirements.txt`: ROS 2 Jazzy's `cv_bridge` needs NumPy 1.x, and the detector crashes with NumPy 2.

```bash
python3 -m venv --system-site-packages ~/yolo_venv
~/yolo_venv/bin/pip install -r ~/ure5/src/ure5_perception/requirements.txt
```

## Run (every time)

Terminal 1: start the simulation.

```bash
pkill -f "[g]z sim"   # stop a Gazebo server left over from an earlier run, if any
cd ~/ure5
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch ure5_bringup sim.launch.py detector:=yolo
```

This starts Gazebo, the robot, controllers, camera bridge, gripper, MoveIt, RViz, the YOLO detector and the orchestrator. Wait until terminal 1 prints `at ready pose, waiting for orders on /order` (about a minute).

Terminal 2: send an order and follow its progress.

```bash
cd ~/ure5
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 topic pub --once /order ure5_interfaces/msg/Order \
  "{order_id: 'demo', items: ['coke_can', 'cracker_box'], tote: 'tote_2'}"
ros2 topic echo /order_status
```

The arm scans the shelf, picks each item and places it in the tote. The last status is `ORDER_DONE`. Stop the simulation with Ctrl+C in terminal 1.

After changing `.msg`/`.srv` files, `CMakeLists.txt`, `setup.py` or adding files, run `colcon build --symlink-install` and `source install/setup.bash` again. Edits to existing Python files need no rebuild.

Launch arguments:

| Argument | Default | Description |
|---|---|---|
| `detector` | `ground_truth` | `yolo` (trained model), `ground_truth` (Gazebo's true poses, for testing) or `none` |
| `gazebo_gui` | `true` | `false` runs Gazebo headless |
| `launch_rviz` | `true` | `false` skips RViz |
| `orchestrator` | `true` | `false` leaves out the orchestrator |
| `yolo_python` | `~/yolo_venv/bin/python` | Python interpreter with ultralytics |

## Isaac Sim backend (optional)

`ure5_isaac` runs the same stack on Isaac Sim 6.2 instead of Gazebo. It needs an NVIDIA RTX GPU and Isaac Sim installed at `~/isaacsim`, or pass `isaac_root:=<path>`. The robot comes from the same xacro, the world from the same SDF, and the controller names and camera topics are the same, so MoveIt, the gripper node, the orchestrator and both detectors run unchanged.

```bash
pkill -f "[g]z sim"
cd ~/ure5
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch ure5_isaac isaac.launch.py   # headless:=true, launch_rviz:=false, detector:=yolo
```

The first start converts the robot and the meshes to USD in `~/.cache/ure5_isaac` (a few minutes). Later starts reuse that cache. Wait for `at ready pose, waiting for orders on /order`, then send orders as above. The YOLO model was trained on Gazebo renders, so expect lower accuracy on Isaac's images until it is retrained on Isaac frames.

## Retraining the detector

The trained model is included (`src/ure5_perception/models/items_yolo26n.pt`), so this is not needed to run the demo. To regenerate the dataset (auto-labelled renders from a headless Gazebo) and retrain:

```bash
python3 src/ure5_perception/training/gen_dataset.py --scenes 1500
cd src/ure5_perception/training
~/yolo_venv/bin/yolo detect train model=yolo26n.pt data=dataset/data.yaml epochs=100 imgsz=640 batch=32
```

## Model credits

The shelf, conveyor and item models come from Gazebo Fuel, the YCB object set and Google Scanned Objects (CC-BY 4.0). The RG6 meshes come from [rg6_gripper_description](https://github.com/Zhengxuez/rg6_gripper_description). Sources and changes are listed in [src/ure5_gazebo/README.md](src/ure5_gazebo/README.md).

## License

Apache-2.0 (see [LICENSE](LICENSE)). Third-party models keep their own licenses (CC-BY 4.0 and the RG6 mesh license in `src/ure5_description/meshes/rg6/LICENSE`).
