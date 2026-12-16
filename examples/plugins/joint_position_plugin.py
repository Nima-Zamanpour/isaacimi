from isaacimi.robot_plugin import ImiRobotPlugin
from std_msgs.msg import Float64MultiArray, Bool
import numpy as np

class JointPositionPlugin(ImiRobotPlugin):
    """Controls specific joints by position (angle) using Float64MultiArray topic.
    
    Usage:
        ros2 topic pub /lift_cmd std_msgs/msg/Float64MultiArray "data: [1.57, 0.785]"
    """
    
    def on_plugin_load(
        self,
        topic_name: str = "lift_cmd",
        joint_names: list = None,
        max_velocity: float = 0.5,
        max_velocities: list = None,
        kp: float = 2.0,
        speed_topic: str = None,
        enable_topic: str = None,
        lock_joints: bool = False,
        lock_stiffness: float = 2000.0,
        lock_damping: float = 200.0,
        start_enabled: bool = False,
    ):
        """
        Args:
            topic_name: ROS2 topic name to subscribe to
            joint_names: List of joint names to control in order [joint1, joint2, ...]
        """
        if joint_names is None:
            raise ValueError("joint_names parameter is required. Provide list of joint names.")
        
        self.joint_names = joint_names
        self.target_positions = None
        self.joint_indices = None
        self.kp = float(kp)
        self.max_velocity_default = float(max_velocity)
        self.max_velocities = max_velocities
        self.enabled = bool(start_enabled)
        self._request_stop = False
        self._has_command = False
        self.lock_joints = bool(lock_joints)
        self.lock_stiffness = float(lock_stiffness)
        self.lock_damping = float(lock_damping)
        
        # Subscribe to Float64MultiArray topic
        self.ros_node.create_subscription(
            Float64MultiArray, 
            f"{topic_name}", 
            self._position_callback, 
            10
        )

        if speed_topic:
            self.ros_node.create_subscription(
                Float64MultiArray,
                f"{speed_topic}",
                self._speed_callback,
                10,
            )

        if enable_topic:
            self.ros_node.create_subscription(
                Bool,
                f"{enable_topic}",
                self._enable_callback,
                10,
            )
        
        self.ros_node.get_logger().info(
            f"JointPositionPlugin initialized. Listening on /{topic_name} for joints: {joint_names}"
        )

        if speed_topic:
            self.ros_node.get_logger().info(
                f"JointPositionPlugin speed control on /{speed_topic}"
            )

        if enable_topic:
            self.ros_node.get_logger().info(
                f"JointPositionPlugin enable control on /{enable_topic}"
            )
    
    def initialize(self, robot):
        """Called after physics is initialized to get joint indices."""
        self.joint_indices = []
        
        for joint_name in self.joint_names:
            try:
                joint_idx = robot.get_dof_index(joint_name)
                self.joint_indices.append(joint_idx)
                self.ros_node.get_logger().info(
                    f"Found joint '{joint_name}' at index {joint_idx}"
                )
            except Exception as e:
                self.ros_node.get_logger().error(
                    f"Could not find joint '{joint_name}': {e}"
                )
                raise
        
        # Initialize target positions to current positions
        current_positions = robot.get_joint_positions()
        self.target_positions = [current_positions[idx] for idx in self.joint_indices]

        # Optionally lock joints with high stiffness/damping
        if self.lock_joints:
            try:
                dof_props = robot.get_dof_properties()
                for idx in self.joint_indices:
                    if "stiffness" in dof_props.dtype.names:
                        dof_props["stiffness"][idx] = self.lock_stiffness
                    if "damping" in dof_props.dtype.names:
                        dof_props["damping"][idx] = self.lock_damping
                robot.set_dof_properties(dof_props)
                self.ros_node.get_logger().info(
                    f"Locked joints with stiffness={self.lock_stiffness}, damping={self.lock_damping}"
                )
            except Exception as e:
                self.ros_node.get_logger().warn(f"Failed to lock joints: {e}")

        # Initialize max velocities per joint
        if self.max_velocities is None:
            self.max_velocities = [self.max_velocity_default for _ in self.joint_indices]
        elif len(self.max_velocities) != len(self.joint_indices):
            self.ros_node.get_logger().warn(
                "max_velocities length does not match joint_names; using default max_velocity"
            )
            self.max_velocities = [self.max_velocity_default for _ in self.joint_indices]
    
    def _position_callback(self, msg: Float64MultiArray) -> None:
        """Callback when receiving joint position commands."""
        if len(msg.data) != len(self.joint_names):
            self.ros_node.get_logger().warn(
                f"Received {len(msg.data)} values but expected {len(self.joint_names)} joints"
            )
            return

        # Clamp to valid revolute range [-2π, 2π] to avoid PhysX errors
        clamped = []
        for val in msg.data:
            clamped.append(float(np.clip(val, -2.0 * np.pi, 2.0 * np.pi)))
        self.target_positions = clamped
        self._has_command = True
        self.ros_node.get_logger().info(
            f"Setting joint targets: {[f'{name}={pos:.3f}' for name, pos in zip(self.joint_names, self.target_positions)]}"
        )

    def _speed_callback(self, msg: Float64MultiArray) -> None:
        """Callback when receiving joint speed limits."""
        if self.joint_indices is None:
            return

        if len(msg.data) == 1:
            speed = float(msg.data[0])
            self.max_velocities = [abs(speed) for _ in self.joint_indices]
        elif len(msg.data) == len(self.joint_indices):
            self.max_velocities = [abs(float(v)) for v in msg.data]
        else:
            self.ros_node.get_logger().warn(
                f"Received {len(msg.data)} speed values but expected 1 or {len(self.joint_indices)}"
            )
            return

        self.ros_node.get_logger().info(
            f"Updated joint max velocities: {self.max_velocities}"
        )

    def _enable_callback(self, msg: Bool) -> None:
        self.enabled = bool(msg.data)
        if not self.enabled:
            self._request_stop = True
        self.ros_node.get_logger().info(
            f"JointPositionPlugin enabled: {self.enabled}"
        )
    
    def on_physics_step(self, robot, step_size) -> None:
        """Apply position control to joints each physics step."""
        if self.target_positions is None or self.joint_indices is None:
            return

        if not self.enabled or self._request_stop or not self._has_command:
            # Do not command joints unless explicitly enabled and commanded
            self._request_stop = False
            return
        
        # Get current joint positions
        current_positions = robot.get_joint_positions()

        # Step joint positions toward targets with a max delta per step
        next_positions = current_positions.copy()
        for i, (idx, target_pos) in enumerate(zip(self.joint_indices, self.target_positions)):
            max_v = self.max_velocities[i] if self.max_velocities else self.max_velocity_default
            max_delta = float(max_v) * float(step_size)
            error = target_pos - current_positions[idx]
            if not np.isfinite(error):
                continue
            delta = np.clip(error, -max_delta, max_delta)
            next_positions[idx] = current_positions[idx] + delta

        # Apply joint positions directly (more stable than velocity control)
        robot.set_joint_positions(next_positions)
