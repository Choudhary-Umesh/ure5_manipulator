"""One-command bringup of the pick-and-place stack on Isaac Sim instead of Gazebo.

  ros2 launch ure5_isaac isaac.launch.py [headless:=true] [launch_rviz:=false] [detector:=yolo]

Starts:
  - Isaac Sim (isaac_root, default ~/isaacsim) running scripts/isaac_sim.py: the robot,
    the retail_store world, the wrist camera, /clock, item poses on /tf and the in-process
    controller manager (config/controllers.yaml)
  - robot_state_publisher with ure5.urdf.xacro, and the controller spawners
  - the RG6 /gripper/grip service, MoveIt + RViz + shelf scene, the detector and the orchestrator,
    exactly as in ure5_bringup sim.launch.py. detector:=ground_truth reads the item poses from /tf.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import (Command, EnvironmentVariable, EqualsSubstitution, FindExecutable,
                                  LaunchConfiguration, PathJoinSubstitution, PythonExpression)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    def share(pkg, *path):
        return PathJoinSubstitution([FindPackageShare(pkg), *path])

    sim_time = {"use_sim_time": True}
    isaac_root = LaunchConfiguration("isaac_root")
    isaac = ExecuteProcess(
        cmd=[PathJoinSubstitution([isaac_root, "python.sh"]), share("ure5_isaac", "scripts", "isaac_sim.py"),
             PythonExpression(["'--headless' if '", LaunchConfiguration("headless"), "' == 'true' else ''"]),
             PythonExpression(["'--record=' + '", LaunchConfiguration("record"), "' if '",
                               LaunchConfiguration("record"), "' else ''"])],
        # With system Jazzy sourced, Isaac loads its own bundled sdformat URDF plugin, which needs the
        # bundled libtinyxml2.so.9 (Ubuntu 24.04 has .so.10). Appended, so system libraries still win.
        additional_env={"LD_LIBRARY_PATH": [EnvironmentVariable("LD_LIBRARY_PATH", default_value=""), ":",
                                            isaac_root, "/exts/isaacsim.ros2.core/jazzy/lib"]},
        output="screen",
    )
    description = ParameterValue(Command([
        FindExecutable(name="xacro"), " ", share("ure5_description", "urdf", "ure5.urdf.xacro"),
        " name:=ur ur_type:=ur5e"]), value_type=str)
    state_publisher = Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
                           parameters=[{"robot_description": description}, sim_time])
    # Isaac takes a minute or more to start (longer on the first run, which converts the robot and meshes).
    spawner = Node(package="controller_manager", executable="spawner", output="screen",
                   arguments=["joint_state_broadcaster", "scaled_joint_trajectory_controller", "gripper_controller",
                              "-c", "/controller_manager", "--controller-manager-timeout", "600"])
    gripper = Node(package="ure5_gripper", executable="gripper", output="screen", parameters=[sim_time])
    moveit = IncludeLaunchDescription(
        share("ure5_moveit_config", "launch", "moveit.launch.py"),
        launch_arguments={"launch_rviz": LaunchConfiguration("launch_rviz"), "use_sim_time": "true"}.items(),
    )

    detector = LaunchConfiguration("detector")
    gt_detector = Node(package="ure5_orchestrator", executable="gt_detector", output="screen",
                       parameters=[sim_time, {"pose_source": "tf"}],
                       condition=IfCondition(EqualsSubstitution(detector, "ground_truth")))
    yolo_detector = Node(package="ure5_perception", executable="yolo_detector", output="screen",
                         prefix=LaunchConfiguration("yolo_python"), parameters=[sim_time],
                         condition=IfCondition(EqualsSubstitution(detector, "yolo")))
    orchestrator = Node(package="ure5_orchestrator", executable="orchestrator", output="screen",
                        parameters=[sim_time], condition=IfCondition(LaunchConfiguration("orchestrator")))

    return LaunchDescription([
        DeclareLaunchArgument("isaac_root", default_value=os.path.expanduser("~/isaacsim")),
        DeclareLaunchArgument("headless", default_value="false"),
        DeclareLaunchArgument("record", default_value="", description="directory for overview camera frames"),
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("detector", default_value="ground_truth", choices=["ground_truth", "yolo", "none"]),
        DeclareLaunchArgument("yolo_python", default_value=os.path.expanduser("~/yolo_venv/bin/python")),
        DeclareLaunchArgument("orchestrator", default_value="true"),
        isaac,
        state_publisher,
        spawner,
        gripper,
        moveit,
        gt_detector,
        yolo_detector,
        orchestrator,
    ])
