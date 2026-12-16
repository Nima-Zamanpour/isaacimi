import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    pkg_share = get_package_share_directory('pathplanner')
    
    planner_params = os.path.join(pkg_share, 'config', 'planner_server_params.yaml')
    controller_params = os.path.join(pkg_share, 'config', 'controller_params.yaml')
    
    return LaunchDescription([
        # Planner server
        Node(
            package='nav2_planner',
            executable='planner_server',
            name='planner_server',
            parameters=[planner_params]
        ),
        
        # Controller server
        Node(
            package='nav2_controller',
            executable='controller_server',
            name='controller_server',
            parameters=[controller_params],
            output='screen'
        ),
        
        # Lifecycle manager
        Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager',
            parameters=[{
                'autostart': True,
                'node_names': ['planner_server', 'controller_server']
            }]
        )
    ])
