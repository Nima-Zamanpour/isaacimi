from isaacimi.robot_plugin import ImiRobotPlugin

import math

import numpy as np
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.time import Time
from tf2_ros import TransformBroadcaster


class WheelOdometryPlugin(ImiRobotPlugin):
    """Estimates the pose from the wheel angles, as a real robot does. It drifts when the wheels slip.

    The estimate starts at zero. Nothing in here depends on the simulator.
    """

    def on_plugin_load(
        self,
        wheel_radius: float,
        wheel_base: float,
        left_wheel_joint_name: str,
        right_wheel_joint_name: str,
        topic_name: str = "odom",
        odom_frame_id: str = "odom",
        base_frame_id: str = "base_link",
        publish_tf: bool = True,
    ):
        self.wheel_radius, self.wheel_base = float(wheel_radius), float(wheel_base)
        self.joint_names = (left_wheel_joint_name, right_wheel_joint_name)
        self.odom_frame_id, self.base_frame_id = odom_frame_id, base_frame_id
        self.publisher = self.ros_node.create_publisher(Odometry, topic_name, 10)
        self.broadcaster = TransformBroadcaster(self.ros_node) if publish_tf else None
        self.x = self.y = self.yaw = 0.0
        self.last_angles = None
        self.last_time = None

    def initialize(self, robot) -> None:
        self.wheels = [robot.get_dof_index(name) for name in self.joint_names]

    def pre_physics_step(self, robot, time_step_index: int, simulation_time: float) -> None:
        angles = np.array(robot.get_joint_positions(), dtype=float)[self.wheels]
        if self.last_angles is None:
            self.last_angles, self.last_time = angles, simulation_time
        left, right = (angles - self.last_angles) * self.wheel_radius
        dt = simulation_time - self.last_time
        self.last_angles, self.last_time = angles, simulation_time

        distance, turn = (left + right) / 2, (right - left) / self.wheel_base
        self.x += distance * math.cos(self.yaw + turn / 2)
        self.y += distance * math.sin(self.yaw + turn / 2)
        self.yaw = math.remainder(self.yaw + turn, 2 * math.pi)

        message = Odometry()
        message.header.stamp = Time(nanoseconds=round(simulation_time * 1e9)).to_msg()
        message.header.frame_id = self.odom_frame_id
        message.child_frame_id = self.base_frame_id
        message.pose.pose.position.x, message.pose.pose.position.y = self.x, self.y
        message.pose.pose.orientation.w = math.cos(self.yaw / 2)
        message.pose.pose.orientation.z = math.sin(self.yaw / 2)
        if dt > 0:
            message.twist.twist.linear.x = float(distance / dt)
            message.twist.twist.angular.z = float(turn / dt)
        self.publisher.publish(message)

        if self.broadcaster is not None:
            transform = TransformStamped()
            transform.header = message.header
            transform.child_frame_id = self.base_frame_id
            transform.transform.translation.x, transform.transform.translation.y = self.x, self.y
            transform.transform.rotation = message.pose.pose.orientation
            self.broadcaster.sendTransform(transform)
