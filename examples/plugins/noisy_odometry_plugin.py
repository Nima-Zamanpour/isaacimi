import math

import numpy as np
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.time import Time
from tf2_ros import TransformBroadcaster

from isaacimi.robot_plugin import ImiRobotPlugin
from isaacimi.sim2d.motion import NOISE_PRESETS, OmniOdometry, relative


class NoisyOdometryPlugin(ImiRobotPlugin):
    """Wheel odometry of a robot that can drive in any direction. It drifts away from the true pose.

    The simulated wheels of the evorobot slide instead of rolling, so their angles say nothing about its motion. This
    plugin takes the true motion instead and adds the errors that wheel encoders would have.
    """

    def on_plugin_load(
        self,
        topic_name: str = "odom",
        odom_frame_id: str = "odom",
        base_frame_id: str = "base_link",
        noise: str = "medium",
        seed: int = 0,
        publish_tf: bool = True,
        rate: float | None = None,
    ):
        """
        Args:
            noise: none, low, medium or high, as in the 2D simulator
            seed: the same seed gives the same errors
            rate: messages per simulated second. By default, there is one in every step.
        """
        if noise not in NOISE_PRESETS:
            raise ValueError(f"Unknown noise '{noise}'. Use one of: {', '.join(NOISE_PRESETS)}")
        self.noise, self.seed = NOISE_PRESETS[noise], int(seed)
        self.odom_frame_id, self.base_frame_id = odom_frame_id, base_frame_id
        self.publisher = self.ros_node.create_publisher(Odometry, topic_name, 10)
        self.broadcaster = TransformBroadcaster(self.ros_node) if publish_tf else None
        self.odometry = None
        self.period = 1 / float(rate) if rate else 0.0

    def pre_physics_step(self, robot, time_step_index: int, simulation_time: float) -> None:
        if self.odometry is not None and simulation_time - self.last_time < self.period - 1e-6:
            return
        position, (w, x, y, z) = robot.get_world_pose()
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        true_pose = np.array([position[0], position[1], yaw])
        if self.odometry is None:
            # Starting at the true pose makes the coordinates of a SLAM map the same as those of the blueprint
            self.odometry = OmniOdometry(self.noise, np.random.default_rng(self.seed), true_pose)
            self.last_pose, self.last_time = true_pose, simulation_time
        measured = self.odometry.update(relative(self.last_pose, true_pose))
        dt = simulation_time - self.last_time
        self.last_pose, self.last_time = true_pose, simulation_time

        x, y, yaw = map(float, self.odometry.pose)
        message = Odometry()
        message.header.stamp = Time(nanoseconds=round(simulation_time * 1e9)).to_msg()
        message.header.frame_id, message.child_frame_id = self.odom_frame_id, self.base_frame_id
        message.pose.pose.position.x, message.pose.pose.position.y = x, y
        message.pose.pose.orientation.w = math.cos(yaw / 2)
        message.pose.pose.orientation.z = math.sin(yaw / 2)
        if dt > 0:
            message.twist.twist.linear.x = float(measured[0] / dt)
            message.twist.twist.linear.y = float(measured[1] / dt)
            message.twist.twist.angular.z = float(measured[2] / dt)
        self.publisher.publish(message)

        if self.broadcaster is not None:
            transform = TransformStamped()
            transform.header, transform.child_frame_id = message.header, self.base_frame_id
            transform.transform.translation.x, transform.transform.translation.y = x, y
            transform.transform.rotation = message.pose.pose.orientation
            self.broadcaster.sendTransform(transform)
