"""One-command bringup of the pick-and-place simulation.

  ros2 launch ure5_bringup sim.launch.py [gazebo_gui:=false] [launch_rviz:=false]

Starts:
  - Gazebo Harmonic with the retail_store world, the UR5e + RG6 + wrist camera, and the UR
    controllers (via ur_simulation_gz's ur_sim_control.launch.py, config/controllers.yaml)
  - ros_gz_bridge for the wrist camera (config/camera_bridge.yaml)
  - the RG6 gripper_controller and the /gripper/grip service (ure5_gripper)
  - MoveIt move_group, RViz and the shelf planning scene (ure5_moveit_config moveit.launch.py)
  - the item detector on /detect_items: detector:=yolo (trained model on the wrist camera, runs
    under yolo_python, default ~/yolo_venv/bin/python), detector:=ground_truth (Gazebo's true
    poses, the default; for testing and as the accuracy reference) or detector:=none
  - the order orchestrator (orchestrator:=false to leave it out); send orders on /order
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import EqualsSubstitution, LaunchConfiguration, PathJoinSubstitution
import os

from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    def share(pkg, *path):
        return PathJoinSubstitution([FindPackageShare(pkg), *path])

    # Scoped, so the launch_rviz:=false given to UR's launch doesn't leak into MoveIt's include below.
    sim = GroupAction(scoped=True, actions=[IncludeLaunchDescription(
        share("ur_simulation_gz", "launch", "ur_sim_control.launch.py"),
        launch_arguments={
            "ur_type": "ur5e",
            "description_file": share("ure5_description", "urdf", "ure5.urdf.xacro"),
            "controllers_file": share("ure5_bringup", "config", "controllers.yaml"),
            "world_file": LaunchConfiguration("world_file"),
            "gazebo_gui": LaunchConfiguration("gazebo_gui"),
            "launch_rviz": "false",  # MoveIt's RViz below replaces UR's
        }.items(),
    )])
    camera_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="camera_bridge",
        parameters=[{"config_file": share("ure5_bringup", "config", "camera_bridge.yaml"), "use_sim_time": True}],
        output="screen",
    )
    # RG6: gripper_controller (config/controllers.yaml) and the /gripper/grip service on top of it.
    gripper_spawner = Node(package="controller_manager", executable="spawner", output="screen",
                           arguments=["gripper_controller", "-c", "/controller_manager",
                                      "--controller-manager-timeout", "120"])
    gripper = Node(package="ure5_gripper", executable="gripper", output="screen",
                   parameters=[{"use_sim_time": True}])
    moveit = IncludeLaunchDescription(
        share("ure5_moveit_config", "launch", "moveit.launch.py"),
        launch_arguments={"launch_rviz": LaunchConfiguration("launch_rviz"), "use_sim_time": "true"}.items(),
    )

    is_gt = IfCondition(EqualsSubstitution(LaunchConfiguration("detector"), "ground_truth"))
    gt_detector = Node(package="ure5_orchestrator", executable="gt_detector", output="screen",
                       parameters=[{"use_sim_time": True}], condition=is_gt)
    yolo_detector = Node(package="ure5_perception", executable="yolo_detector", output="screen",
                         prefix=LaunchConfiguration("yolo_python"),  # the Python that has ultralytics
                         parameters=[{"use_sim_time": True}],
                         condition=IfCondition(EqualsSubstitution(LaunchConfiguration("detector"), "yolo")))
    orchestrator = Node(package="ure5_orchestrator", executable="orchestrator", output="screen",
                        parameters=[{"use_sim_time": True}], condition=IfCondition(LaunchConfiguration("orchestrator")))

    return LaunchDescription([
        DeclareLaunchArgument("gazebo_gui", default_value="true"),
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("world_file", default_value=share("ure5_gazebo", "worlds", "retail_store.sdf")),
        DeclareLaunchArgument("detector", default_value="ground_truth", choices=["ground_truth", "yolo", "none"]),
        DeclareLaunchArgument("yolo_python", default_value=os.path.expanduser("~/yolo_venv/bin/python")),
        DeclareLaunchArgument("orchestrator", default_value="true"),
        sim,
        camera_bridge,
        gripper_spawner,
        gripper,
        moveit,
        gt_detector,
        yolo_detector,
        orchestrator,
    ])
