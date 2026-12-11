"""MoveIt 2 (move_group + RViz) for the UR5e + RG6 + wrist camera, plus the shelf collision scene.

Run it next to a simulation that uses the same robot description, for example
  ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur5e launch_rviz:=false \
      description_file:=<ure5_description>/urdf/ure5.urdf.xacro world_file:=<ure5_gazebo>/worlds/retail_store.sdf
  ros2 launch ure5_moveit_config moveit.launch.py

Adapted from ur_moveit_config/launch/ur_moveit.launch.py. Joint-limit and Pilz configs
come from ur_moveit_config unchanged. config/kinematics.yaml (longer IK timeout) and
config/moveit_controllers.yaml (only the controller the sim activates) are ours.
Pipelines are OMPL (default, free-space moves) and Pilz (LIN for straight approach and retreat).
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    ur_moveit = Path(get_package_share_directory("ur_moveit_config"))
    description = Path(get_package_share_directory("ure5_description"))
    world = Path(get_package_share_directory("ure5_gazebo")) / "worlds" / "retail_store.sdf"

    moveit_config = (
        MoveItConfigsBuilder(robot_name="ur", package_name="ure5_moveit_config")
        .robot_description(str(description / "urdf" / "ure5.urdf.xacro"), {"name": "ur", "ur_type": "ur5e"})
        .robot_description_semantic("srdf/ure5.srdf.xacro", {"name": "ur"})
        .robot_description_kinematics("config/kinematics.yaml")
        .joint_limits(str(ur_moveit / "config" / "joint_limits.yaml"))
        .trajectory_execution("config/moveit_controllers.yaml")
        .pilz_cartesian_limits(str(ur_moveit / "config" / "pilz_cartesian_limits.yaml"))
        .planning_pipelines(default_planning_pipeline="ompl", pipelines=["ompl", "pilz_industrial_motion_planner"])
        .to_moveit_configs()
    )
    use_sim_time = {"use_sim_time": LaunchConfiguration("use_sim_time")}

    move_group = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[moveit_config.to_dict(), use_sim_time, {"publish_robot_description_semantic": True}],
    )
    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2_moveit",
        output="log",
        arguments=["-d", str(ur_moveit / "config" / "moveit.rviz")],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
            moveit_config.planning_pipelines,
            moveit_config.joint_limits,
            use_sim_time,
        ],
        condition=IfCondition(LaunchConfiguration("launch_rviz")),
    )
    shelf_scene = Node(
        package="ure5_moveit_config",
        executable="shelf_scene.py",
        output="screen",
        arguments=[str(world)],  # static models, including the totes (static in the world's <include>)
        parameters=[use_sim_time],
    )

    return LaunchDescription([
        DeclareLaunchArgument("launch_rviz", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        move_group,
        rviz,
        shelf_scene,
    ])
