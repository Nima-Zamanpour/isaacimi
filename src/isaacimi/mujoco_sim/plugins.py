"""MuJoCo versions of the example plugins that are written for Isaac Sim.

They have the names and parameters of the originals, so a blueprint works in both simulators. Plugins that use
nothing but ROS 2 and the robot, such as ``BatteryPlugin`` or ``StaticTFPlugin``, need no version of their own.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.time import Time
from sensor_msgs.msg import JointState, LaserScan, PointCloud2, PointField
from std_msgs.msg import Bool, Float64MultiArray
from tf2_ros import TransformBroadcaster

from ..robot_plugin import ImiRobotPlugin
from .lidar import RayLidar


def to_stamp(simulation_time: float):
    return Time(nanoseconds=round(simulation_time * 1e9)).to_msg()


class Rate:
    """Tells a plugin in which steps it should publish. With many programs that listen, each message costs time."""

    def __init__(self, rate: float | None) -> None:
        """``rate`` is in messages per simulated second. None means in every step."""
        self.period, self.next = 1 / float(rate) if rate else 0.0, 0.0

    def is_due(self, simulation_time: float) -> bool:
        if simulation_time < self.next - 1e-6:
            return False
        self.next = max(self.next + self.period, simulation_time)
        return True


def yaw_of(orientation) -> float:
    w, x, y, z = orientation
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class DifferentialControllerPlugin(ImiRobotPlugin):
    """Turns Twist commands into wheel speeds."""

    def on_plugin_load(
        self,
        topic_name,
        wheel_radius,
        wheel_base,
        left_wheel_joint_name,
        right_wheel_joint_name,
        max_acceleration=1.0,
    ):
        """``max_acceleration`` (m/s^2, at the wheels) keeps light robots from tipping over."""
        self.wheel_radius, self.wheel_base = float(wheel_radius), float(wheel_base)
        self.joint_names = (left_wheel_joint_name, right_wheel_joint_name)
        self.max_acceleration = float(max_acceleration)
        self.command = (0.0, 0.0)
        self.wheel_speeds = np.zeros(2)  # m/s
        self._last_time = None
        self.ros_node.create_subscription(Twist, topic_name, self._on_twist, 1)

    def _on_twist(self, message: Twist) -> None:
        self.command = (message.linear.x, message.angular.z)

    def initialize(self, robot) -> None:
        self.wheels = [robot.get_dof_index(name) for name in self.joint_names]

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        dt = 0.0 if self._last_time is None else simulation_time - self._last_time
        self._last_time = simulation_time
        speed, turn_rate = self.command
        wanted = speed + np.array([-0.5, 0.5]) * turn_rate * self.wheel_base
        change = wanted - self.wheel_speeds
        # Slow both wheels down equally, so that the robot stays on its curve
        largest = np.abs(change).max()
        self.wheel_speeds += change * min(1.0, self.max_acceleration * dt / largest if largest > 0 else 1.0)
        targets = robot.get_joint_velocities()
        targets[self.wheels] = self.wheel_speeds / self.wheel_radius
        robot.set_joint_targets(velocities=targets)


class CmdVelKinematicPlugin(ImiRobotPlugin):
    """Moves the robot as commanded, without wheels or forces."""

    def on_plugin_load(self, topic_name="cmd_vel", yaw_offset_deg=0.0, base_prim_path=None):
        self.yaw_offset = math.radians(float(yaw_offset_deg))
        self.base_prim_path = base_prim_path
        self.command = np.zeros(3)  # forwards, sideways, turning
        self.ros_node.create_subscription(Twist, topic_name, self._on_twist, 10)

    def _on_twist(self, message: Twist) -> None:
        self.command = np.array([message.linear.x, message.linear.y, message.angular.z])

    def on_physics_step(self, robot, step_size) -> None:
        position, orientation = robot.get_world_pose()
        base_position, base_orientation = (
            robot.get_prim_pose(self.base_prim_path) if self.base_prim_path else (position, orientation)
        )
        forwards, sideways, turn_rate = self.command
        direction = yaw_of(base_orientation) + self.yaw_offset
        cos, sin = math.cos(direction), math.sin(direction)
        moved = np.array([cos * forwards - sin * sideways, sin * forwards + cos * sideways]) * step_size

        # Turn around the base link, which may not be in the centre of the robot
        turn = turn_rate * step_size
        arm = (position - base_position)[:2]
        cos, sin = math.cos(turn), math.sin(turn)
        position[:2] = base_position[:2] + moved + [cos * arm[0] - sin * arm[1], sin * arm[0] + cos * arm[1]]
        w, x, y, z = orientation
        c, s = math.cos(turn / 2), math.sin(turn / 2)
        robot.set_world_pose(position, [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w])
        # Without this, friction and gravity would keep changing the speed that MuJoCo remembers
        robot.set_linear_velocity([0.0, 0.0, min(robot.get_linear_velocity()[2], 0.0)])
        robot.set_angular_velocity([0.0, 0.0, 0.0])


class PoseOdometryPlugin(ImiRobotPlugin):
    """Publishes the true pose as odometry, on a topic and as a transform."""

    def on_plugin_load(
        self,
        topic_name="odom",
        odom_frame_id="odom",
        base_frame_id="base_link",
        publish_tf=True,
        yaw_offset_deg=0.0,
        pose_prim_path=None,
        rate=None,
    ):
        self.rate = Rate(rate)
        self.odom_frame_id, self.base_frame_id = str(odom_frame_id), str(base_frame_id)
        self.yaw_offset = math.radians(float(yaw_offset_deg))
        self.pose_prim_path = pose_prim_path
        self.publisher = self.ros_node.create_publisher(Odometry, str(topic_name), 10)
        self.broadcaster = TransformBroadcaster(self.ros_node) if publish_tf else None
        self._last = None

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        if not self.rate.is_due(simulation_time):
            return
        position, orientation = (
            robot.get_prim_pose(self.pose_prim_path) if self.pose_prim_path else robot.get_world_pose()
        )
        yaw = yaw_of(orientation) + self.yaw_offset
        current = (simulation_time, position[0], position[1], yaw)
        last, self._last = self._last or current, current
        dt = simulation_time - last[0]
        velocity = np.zeros(3)
        if dt > 0:
            dx, dy = (position[0] - last[1]) / dt, (position[1] - last[2]) / dt
            turned = math.remainder(yaw - last[3], 2 * math.pi)
            velocity[:] = (
                math.cos(yaw) * dx + math.sin(yaw) * dy,
                -math.sin(yaw) * dx + math.cos(yaw) * dy,
                turned / dt,
            )
        publish_odometry(
            self.publisher, self.broadcaster, simulation_time, self.odom_frame_id, self.base_frame_id,
            (position[0], position[1], yaw), velocity,
        )  # fmt: skip


def publish_odometry(publisher, broadcaster, simulation_time, odom_frame_id, base_frame_id, pose, velocity) -> None:
    """Publish a pose (x, y, yaw) and a velocity (forwards, sideways, turning), and the transform if wanted."""
    x, y, yaw = map(float, pose)
    message = Odometry()
    message.header.stamp = to_stamp(simulation_time)
    message.header.frame_id, message.child_frame_id = odom_frame_id, base_frame_id
    message.pose.pose.position.x, message.pose.pose.position.y = x, y
    message.pose.pose.orientation.w = math.cos(yaw / 2)
    message.pose.pose.orientation.z = math.sin(yaw / 2)
    message.twist.twist.linear.x, message.twist.twist.linear.y = float(velocity[0]), float(velocity[1])
    message.twist.twist.angular.z = float(velocity[2])
    publisher.publish(message)

    if broadcaster is not None:
        transform = TransformStamped()
        transform.header, transform.child_frame_id = message.header, base_frame_id
        transform.transform.translation.x, transform.transform.translation.y = x, y
        transform.transform.rotation = message.pose.pose.orientation
        broadcaster.sendTransform(transform)


class RTXLidarPlugin(ImiRobotPlugin):
    """Publishes LaserScan or PointCloud2 messages. The name is that of the Isaac Sim plugin, it needs no RTX.

    A scan takes longer than a step of the simulation, so another thread measures it on a copy of the world. It is
    published ``DELAY`` steps later, but with the time of the measurement.
    """

    DELAY = 5

    def on_plugin_load(
        self,
        parent_prim,
        config,
        topic_name,
        frame_id,
        data_type,
        lidar_name="lidar",
        translation=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        num_beams=None,
        rate=None,
        max_range=50.0,
        range_std=0.01,
        channels=16,
    ):
        """The scan rate and number of beams are taken from names such as OS0_REV6_128ch10hz1024res."""
        if data_type not in ("LaserScan", "PointCloud2"):
            raise ValueError(f"Invalid data_type '{data_type}' for RTXLidarPlugin. Use LaserScan or PointCloud2.")
        match = re.search(r"(\d+)hz(\d+)res", config)
        self.period = 1 / float(rate or (match[1] if match else 10))
        self.lidar_settings = {
            "parent_prim": parent_prim,
            "translation": translation,
            "rotation": rotation,
            "num_beams": int(num_beams or (match[2] if match else 1024)),
            # An OS0 looks 45 degrees up and down. All of its 128 rows would be too slow here.
            "elevations": np.radians(np.linspace(-45, 45, channels)) if data_type == "PointCloud2" else (0.0,),
            "max_range": float(max_range),
            "range_std": float(range_std),
        }
        self.frame_id = frame_id
        message_type = LaserScan if data_type == "LaserScan" else PointCloud2
        self.publish = self._publish_scan if data_type == "LaserScan" else self._publish_points
        self.publisher = self.ros_node.create_publisher(message_type, topic_name, 10)
        self._next_scan = 0.0

    def set_up_scene(self, robot, scene) -> None:
        self.model, self.data, self.snapshot = scene.model, scene.data, mujoco.MjData(scene.model)
        self.lidar = RayLidar(self.model, self.snapshot, **self.lidar_settings)
        self.thread, self.pending = ThreadPoolExecutor(max_workers=1), None

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        if self.pending and time_step_index >= self.pending[0]:
            _, scan, stamp = self.pending
            self.pending = None
            self.publish(scan.result(), stamp)
        if self.pending is None and simulation_time >= self._next_scan - 1e-9:
            self._next_scan += self.period
            mujoco.mj_copyData(self.snapshot, self.model, self.data)
            scan = self.thread.submit(self.lidar.scan)
            self.pending = time_step_index + self.DELAY, scan, to_stamp(simulation_time)

    def cleanup(self, scene) -> None:
        self.thread.shutdown()

    def _publish_scan(self, ranges, stamp) -> None:
        angles = self.lidar.angles
        message = LaserScan()
        message.header.stamp, message.header.frame_id = stamp, self.frame_id
        message.angle_min, message.angle_max = float(angles[0]), float(angles[-1])
        message.angle_increment = 2 * math.pi / len(angles)
        message.scan_time = self.period
        message.range_min, message.range_max = self.lidar.min_range, self.lidar.max_range
        message.ranges = ranges[0].astype(np.float32).tolist()
        self.publisher.publish(message)

    def _publish_points(self, ranges, stamp) -> None:
        points = self.lidar.points(ranges).astype(np.float32)
        message = PointCloud2()
        message.header.stamp, message.header.frame_id = stamp, self.frame_id
        message.height, message.width = 1, len(points)
        message.fields = [
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, name in enumerate("xyz")
        ]
        message.point_step, message.row_step = 12, 12 * len(points)
        message.is_dense = True
        message.data = points.tobytes()
        self.publisher.publish(message)


class JointPositionPlugin(ImiRobotPlugin):
    """Moves joints such as the lift to given angles, with the force of their motors.

    The original sets the angles directly. Here, the motors have to carry the load.
    """

    def on_plugin_load(
        self,
        topic_name="lift_cmd",
        joint_names=None,
        max_velocity=0.5,
        max_velocities=None,
        kp=2.0,
        speed_topic=None,
        enable_topic=None,
        lock_joints=False,
        lock_stiffness=2000.0,
        lock_damping=200.0,
        start_enabled=False,
    ):
        """``kp`` and the lock parameters have no effect: the motors in the USD file hold the joints anyway."""
        if not joint_names:
            raise ValueError("joint_names parameter is required. Provide list of joint names.")
        self.joint_names = list(joint_names)
        self.speeds = np.array(max_velocities or [max_velocity] * len(self.joint_names), dtype=float)
        self.enabled = bool(start_enabled)
        self.goal = None
        self._last_time = None
        self.ros_node.create_subscription(Float64MultiArray, topic_name, self._on_position, 10)
        if speed_topic:
            self.ros_node.create_subscription(Float64MultiArray, speed_topic, self._on_speed, 10)
        if enable_topic:
            self.ros_node.create_subscription(Bool, enable_topic, self._on_enable, 10)

    def _on_position(self, message: Float64MultiArray) -> None:
        if len(message.data) == len(self.joint_names):
            self.goal = np.array(message.data)
        else:
            self.ros_node.get_logger().warning(
                f"Received {len(message.data)} values but expected {len(self.joint_names)} joints"
            )

    def _on_speed(self, message: Float64MultiArray) -> None:
        if len(message.data) in (1, len(self.joint_names)):
            self.speeds[:] = np.abs(message.data)

    def _on_enable(self, message: Bool) -> None:
        self.enabled = message.data

    def initialize(self, robot) -> None:
        self.joints = [robot.get_dof_index(name) for name in self.joint_names]
        self.targets = robot.get_joint_positions()[self.joints]

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        dt = 0.0 if self._last_time is None else simulation_time - self._last_time
        self._last_time = simulation_time
        if self.enabled and self.goal is not None:
            self.targets += np.clip(self.goal - self.targets, -self.speeds * dt, self.speeds * dt)
        targets = robot.get_joint_positions()
        targets[self.joints] = self.targets
        robot.set_joint_targets(positions=targets)


class JointStatePublisherPlugin(ImiRobotPlugin):
    """Publishes the positions and velocities of all joints."""

    def on_plugin_load(self, topic_name="joint_states", rate=None):
        self.rate = Rate(rate)
        self.message = JointState()
        self.publisher = self.ros_node.create_publisher(JointState, topic_name, 10)

    def initialize(self, robot) -> None:
        self.message.name = robot.dof_names

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        if not self.rate.is_due(simulation_time):
            return
        message = self.message
        message.header.stamp = to_stamp(simulation_time)
        message.position = robot.get_joint_positions().tolist()
        message.velocity = robot.get_joint_velocities().tolist()
        self.publisher.publish(message)


REPLACEMENTS = {
    plugin.__name__: plugin
    for plugin in (
        DifferentialControllerPlugin,
        CmdVelKinematicPlugin,
        PoseOdometryPlugin,
        RTXLidarPlugin,
        JointPositionPlugin,
        JointStatePublisherPlugin,
    )
}
