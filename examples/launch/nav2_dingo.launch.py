"""Starts Nav2 for one robot of examples/blueprints/dingo_3x_navigation.yaml.

    ros2 launch examples/launch/nav2_dingo.launch.py robot:=dingo1                 # AMCL on a saved map
    ros2 launch examples/launch/nav2_dingo.launch.py robot:=dingo1 slam:=true      # slam_toolbox, no map needed
"""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node
from launch_ros.parameter_descriptions import ParameterFile
from nav2_common.launch import ReplaceString

EXAMPLES = Path(__file__).resolve().parent.parent


def generate_launch_description():
    robot = LaunchConfiguration("robot")
    slam = LaunchConfiguration("slam")
    # Every robot has its own frames, such as dingo1/odom, because they all share one /tf topic
    params = ParameterFile(
        ReplaceString(source_file=LaunchConfiguration("params_file"), replacements={"<robot>": robot}),
        allow_substs=True,
    )

    def nav2_node(package, executable, condition=None, extra=()):
        return Node(
            package=package, executable=executable, name=executable, namespace=robot,
            parameters=[params, *extra], condition=condition, output="screen",
        )  # fmt: skip

    def lifecycle_manager(name, nodes, condition=None):
        return Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager", name=name, namespace=robot,
            parameters=[{"use_sim_time": True, "autostart": True, "node_names": nodes}],
            condition=condition, output="screen",
        )  # fmt: skip

    localization = UnlessCondition(slam)
    navigation = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot", default_value="dingo1"),
            DeclareLaunchArgument("slam", default_value="false"),
            DeclareLaunchArgument("map", default_value=str(EXAMPLES / "maps" / "warehouse_two_shelves.yaml")),
            DeclareLaunchArgument("params_file", default_value=str(EXAMPLES / "config" / "nav2_params_dingo.yaml")),
            nav2_node("nav2_map_server", "map_server", localization, [{"yaml_filename": LaunchConfiguration("map")}]),
            nav2_node("nav2_amcl", "amcl", localization),
            lifecycle_manager("lifecycle_manager_localization", ["map_server", "amcl"], localization),
            LifecycleNode(
                package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", namespace=robot,
                parameters=[params], remappings=[("/map", "map"), ("/map_metadata", "map_metadata")],
                condition=IfCondition(slam), output="screen",
            ),
            lifecycle_manager("lifecycle_manager_slam", ["slam_toolbox"], IfCondition(slam)),
            nav2_node("nav2_controller", "controller_server"),
            nav2_node("nav2_planner", "planner_server"),
            nav2_node("nav2_behaviors", "behavior_server"),
            nav2_node("nav2_bt_navigator", "bt_navigator"),
            lifecycle_manager("lifecycle_manager_navigation", navigation),
        ]
    )  # fmt: skip
