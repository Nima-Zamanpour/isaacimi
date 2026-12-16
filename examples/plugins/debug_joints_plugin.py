from isaacimi.robot_plugin import ImiRobotPlugin

class DebugJointsPlugin(ImiRobotPlugin):
    """Plugin to list all available joints in the robot."""
    
    def on_plugin_load(self):
        self.printed = False
    
    def initialize(self, robot):
        """Print all joint information."""
        if not self.printed:
            num_dofs = robot.num_dof
            self.ros_node.get_logger().info(f"Robot has {num_dofs} DOFs (joints)")
            self.ros_node.get_logger().info("=" * 60)
            
            for i in range(num_dofs):
                joint_name = robot.dof_names[i] if hasattr(robot, 'dof_names') else f"Joint_{i}"
                self.ros_node.get_logger().info(f"Joint {i}: {joint_name}")
            
            self.ros_node.get_logger().info("=" * 60)
            self.printed = True
