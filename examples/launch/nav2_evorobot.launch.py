"""Starts SLAM and Nav2 for the robot of examples/blueprints/evorobot_shelf_navigation.yaml.

    ros2 launch examples/launch/nav2_evorobot.launch.py                # with the SLAM of this repository
    ros2 launch examples/launch/nav2_evorobot.launch.py slam:=true     # with slam_toolbox

Compared to the Dingo, this adds a filter that removes a carried shelf from the lidar scan, and a keep-out map for
racks that are too low for a shelf. The shelf transport node switches the keep-out map on when the robot is loaded.
"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

EXAMPLES = Path(__file__).resolve().parent.parent


def generate_launch_description():
    robot = LaunchConfiguration("robot")
    clock = {"use_sim_time": True}
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot", default_value="evorobot"),
            DeclareLaunchArgument("slam", default_value="isaacimi"),
            DeclareLaunchArgument("slam_scan", default_value="scan_filtered", description="scan for slam:=isaacimi"),
            DeclareLaunchArgument(
                "params_file", default_value=str(EXAMPLES / "config" / "nav2_params_evorobot_shelves.yaml")
            ),
            DeclareLaunchArgument(
                "keepout_map", default_value=str(EXAMPLES / "maps" / "warehouse_two_shelves_keepout.yaml")
            ),
            ExecuteProcess(
                cmd=[sys.executable, str(EXAMPLES / "nodes" / "load_filter_node.py"), "--robot", robot],
                output="screen",
            ),
            Node(
                package="nav2_map_server", executable="map_server", name="keepout_map_server", namespace=robot,
                parameters=[
                    clock, {"yaml_filename": LaunchConfiguration("keepout_map"), "topic_name": "keepout_mask"}
                ],
                output="screen",
            ),
            Node(
                package="nav2_map_server", executable="costmap_filter_info_server", name="costmap_filter_info_server",
                namespace=robot,
                parameters=[
                    clock,
                    # The costmaps have their own namespaces, so they need the full name of the mask
                    {"type": 0, "filter_info_topic": "keepout_info", "mask_topic": ["/", robot, "/keepout_mask"]},
                ],
                output="screen",
            ),
            Node(
                package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_keepout",
                namespace=robot,
                parameters=[
                    clock, {"autostart": True, "node_names": ["keepout_map_server", "costmap_filter_info_server"]}
                ],
                output="screen",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(EXAMPLES / "launch" / "nav2_dingo.launch.py")),
                launch_arguments={
                    "robot": robot,
                    "slam": LaunchConfiguration("slam"),
                    "scan_topic": LaunchConfiguration("slam_scan"),
                    "params_file": LaunchConfiguration("params_file"),
                }.items(),
            ),
        ]
    )  # fmt: skip
