"""Small ROS 2 tools that work with any simulator or robot: drive along waypoints and record data for SLAM."""

from __future__ import annotations

import math
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from .sim2d.motion import compose, relative
from .sim2d.recording import Recording
from .sim2d.scenario import WAYPOINT_TOLERANCE, drive_command


class RosToolError(RuntimeError):
    """Raised when a tool cannot do its job, e.g. because a topic is missing."""


def _init_ros() -> None:
    """Start ROS 2, but let Ctrl+C raise KeyboardInterrupt instead of shutting ROS down in the middle of a call."""
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)


def spin(node: Node) -> None:
    """Like ``rclpy.spin``, with the faster executor if ROS 2 has it.

    The usual one checks every subscription, timer and service again for each message. With transforms and a clock that
    arrive a hundred times per second, nodes would spend most of their time on that.
    """
    try:
        from rclpy.experimental import EventsExecutor
    except ImportError:  # older versions of ROS 2
        rclpy.spin(node)
    else:
        rclpy.spin(node, executor=EventsExecutor())


def pose_from_odometry(message: Odometry) -> np.ndarray:
    position, q = message.pose.pose.position, message.pose.pose.orientation
    return np.array([position.x, position.y, yaw_of(q)])


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def drive_waypoints(
    robot: str, waypoints: list, pose_topic: str, max_speed: float, max_turn_rate: float, timeout: float = 20.0
) -> None:
    """Drive a robot through waypoints, given in the frame of the pose topic, and stop at the last one.

    There is no obstacle avoidance. Fails if the robot makes no progress for ``timeout`` seconds of its own time.
    """
    _init_ros()
    node = Node("waypoint_driver", namespace=robot)
    publisher = node.create_publisher(Twist, "cmd_vel", 1)
    remaining = list(waypoints)
    progress = {"closest": math.inf, "since": 0.0, "now": 0.0}

    def on_pose(message: Odometry) -> None:
        pose, progress["now"] = pose_from_odometry(message), _seconds(message.header.stamp)
        while remaining and math.dist(pose[:2], remaining[0]) <= WAYPOINT_TOLERANCE:
            remaining.pop(0)
            progress["closest"] = math.inf
        command = Twist()
        if remaining:
            distance = math.dist(pose[:2], remaining[0])
            if distance < progress["closest"] - 0.05:
                progress.update(closest=distance, since=progress["now"])
            linear, angular = drive_command(pose, remaining[0], max_speed, max_turn_rate)
            command.linear.x, command.angular.z = float(linear), float(angular)
        publisher.publish(command)

    node.create_subscription(Odometry, pose_topic, on_pose, 1)
    last_message, last_time = time.monotonic(), None
    try:
        while remaining:
            rclpy.spin_once(node, timeout_sec=0.5)
            if progress["now"] != last_time:
                last_message, last_time = time.monotonic(), progress["now"]
            elif time.monotonic() - last_message > 10.0:
                raise RosToolError(f"No messages on {node.resolve_topic_name(pose_topic)}")
            if progress["now"] - progress["since"] > timeout and math.isfinite(progress["closest"]):
                raise RosToolError(f"{robot} is stuck on its way to {tuple(remaining[0])}")
    finally:
        publisher.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


class Recorder(Node):
    """Collects lidar scans, odometry and the true pose."""

    def __init__(self, robot: str, scan_topic: str, odom_topic: str, truth_topic: str) -> None:
        super().__init__("slam_recorder", namespace=robot)
        self.scans: list[LaserScan] = []
        self.paths: dict[str, list] = {odom_topic: [], truth_topic: []}
        self.topics = (odom_topic, truth_topic)
        self.base_frame = None
        self.lidar_pose = None  # of the lidar on the robot
        self.last_arrival = None
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self)
        self.create_subscription(LaserScan, scan_topic, self._on_scan, qos_profile_sensor_data)
        for topic in self.topics:
            self.create_subscription(Odometry, topic, lambda m, t=topic: self._on_pose(t, m), 50)

    def _on_pose(self, topic: str, message: Odometry) -> None:
        self.base_frame = message.child_frame_id
        self.paths[topic].append([_seconds(message.header.stamp), *pose_from_odometry(message)])

    def _on_scan(self, message: LaserScan) -> None:
        self.last_arrival = time.monotonic()
        self.scans.append(message)
        if self.lidar_pose is None and self.base_frame:
            try:
                found = self._tf.lookup_transform(self.base_frame, message.header.frame_id, Time()).transform
            except TransformException:
                return
            self.lidar_pose = np.array([found.translation.x, found.translation.y, yaw_of(found.rotation)])

    def result(self) -> Recording:
        """The poses in the result are those of the lidar, because this is what SLAM estimates."""
        for topic in self.topics:
            if len(self.paths[topic]) < 2:
                raise RosToolError(f"Received no data on {self.resolve_topic_name(topic)}")
        if self.lidar_pose is None:
            raise RosToolError("There is no transform from the robot to the lidar")
        odom, truth = (np.array(self.paths[topic]) for topic in self.topics)
        start, end = max(odom[0, 0], truth[0, 0]), min(odom[-1, 0], truth[-1, 0])
        scans = [s for s in self.scans if start <= _seconds(s.header.stamp) <= end]
        if len(scans) < 2:
            raise RosToolError("Received no lidar scans")

        times = np.array([_seconds(s.header.stamp) for s in scans])
        true_poses, odom_poses = (compose(_interpolate(path, times), self.lidar_pose) for path in (truth, odom))
        ranges = np.array([s.ranges for s in scans], dtype=np.float32)
        ranges[~((ranges >= scans[0].range_min) & (ranges <= scans[0].range_max))] = np.inf
        return Recording(
            times=times - times[0],
            true_poses=true_poses,
            odom_poses=relative(odom_poses[0], odom_poses),
            scans=ranges,
            angles=scans[0].angle_min + scans[0].angle_increment * np.arange(ranges.shape[1]),
            max_range=float(scans[0].range_max),
        )


def _interpolate(path: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Poses at the given times from rows of time, x, y and yaw."""
    path = path[np.argsort(path[:, 0], kind="stable")]
    columns = (path[:, 1], path[:, 2], np.unwrap(path[:, 3]))
    return np.stack([np.interp(times, path[:, 0], column) for column in columns], axis=-1)


def record(
    robot: str, scan_topic: str, odom_topic: str, truth_topic: str, duration: float | None = None, wait: float = 30.0
) -> Recording:
    """Record until Ctrl+C, until the scans stop, or for a number of seconds of the robot's time."""
    _init_ros()
    recorder = Recorder(robot, scan_topic, odom_topic, truth_topic)
    started = time.monotonic()
    try:
        while True:
            rclpy.spin_once(recorder, timeout_sec=0.5)
            if recorder.last_arrival is None:
                if time.monotonic() - started > wait:
                    raise RosToolError(f"No messages on {recorder.resolve_topic_name(scan_topic)}")
                continue
            if time.monotonic() - recorder.last_arrival > 3.0:
                break
            first, last = (_seconds(recorder.scans[i].header.stamp) for i in (0, -1))
            if duration is not None and last - first >= duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        recorder.destroy_node()
        rclpy.try_shutdown()
    return recorder.result()
