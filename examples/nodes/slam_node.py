#!/usr/bin/env python3
"""ROS 2 node that runs the SLAM of this repository live: scan and odometry in, map and robot position out.

    python3 examples/nodes/slam_node.py --robot evorobot --scan scan_filtered

It publishes the topic map and the transform from map to odom, so it can take the place of slam_toolbox or AMCL for
Nav2. The map uses the coordinates in which the odometry starts.
"""

import argparse
import math
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from isaacimi.ros_tools import spin, yaw_of
from isaacimi.sim2d.motion import compose, relative
from isaacimi.slam.mapping import build_map
from isaacimi.slam.slam import Slam

# Nav2 asks where the robot is now, but SLAM only knows it for the last scan. A correction stays valid for this long.
VALID_FOR = Duration(seconds=0.5)


class SlamNode(Node):
    def __init__(self, robot: str, scan_topic: str, odom_frame: str, map_interval: float) -> None:
        super().__init__(
            "slam", namespace=robot, parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)]
        )
        self.odom_frame = odom_frame
        self.slam = None
        self.waiting = deque(maxlen=20)  # scans for which the odometry has not arrived yet
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.broadcaster = TransformBroadcaster(self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_publisher = self.create_publisher(OccupancyGrid, "map", latched)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, qos_profile_sensor_data)
        self.create_timer(0.02, self.process_scans)

        # Drawing the map takes longer than a scan, so another thread does it
        self.map_interval = map_interval
        self.worker = ThreadPoolExecutor(1)
        self.drawing = None
        self.drawn_keyframes = 0
        self.last_map = -math.inf
        self.create_timer(0.2, self.update_map)

    def on_scan(self, message: LaserScan) -> None:
        self.waiting.append(message)
        self.process_scans()

    def process_scans(self) -> None:
        while self.waiting:
            scan = self.waiting[0]
            stamp = Time.from_msg(scan.header.stamp)
            try:
                found = self.tf_buffer.lookup_transform(self.odom_frame, scan.header.frame_id, stamp).transform
            except TransformException:
                return  # try again later
            self.waiting.popleft()
            self.process(scan, np.array([found.translation.x, found.translation.y, yaw_of(found.rotation)]))

    def process(self, scan: LaserScan, odom_pose: np.ndarray) -> None:
        """``odom_pose`` is the pose of the lidar according to the odometry."""
        ranges = np.array(scan.ranges, dtype=float)
        ranges[~((ranges >= scan.range_min) & (ranges <= scan.range_max))] = np.inf
        if self.slam is None:
            self.slam = Slam(scan.angle_min + scan.angle_increment * np.arange(len(ranges)), start_pose=odom_pose)
            self.get_logger().info(f"SLAM starts at x={odom_pose[0]:.2f}, y={odom_pose[1]:.2f}")
        loops = len(self.slam.loop_closures)
        pose = self.slam.add_scan(odom_pose, ranges)
        if len(self.slam.loop_closures) > loops:
            self.get_logger().info("Recognised a place and corrected the map")

        x, y, yaw = map(float, compose(pose, relative(odom_pose, np.zeros(3))))
        message = TransformStamped()
        message.header.stamp = (Time.from_msg(scan.header.stamp) + VALID_FOR).to_msg()
        message.header.frame_id, message.child_frame_id = "map", self.odom_frame
        message.transform.translation.x, message.transform.translation.y = x, y
        message.transform.rotation.w, message.transform.rotation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        self.broadcaster.sendTransform(message)

    def update_map(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.drawing is not None and self.drawing.done():
            self.publish_map(self.drawing.result())
            # The more there is to draw, the longer it takes. This leaves most of the time for everything else.
            self.last_map = max(self.last_map, now + 3 * (now - self.last_map) - self.map_interval)
            self.drawing = None
        if self.drawing is None and self.slam and now - self.last_map > self.map_interval:
            poses, scans = self.slam.keyframe_poses, self.slam.keyframe_scans
            if len(poses) > self.drawn_keyframes:
                self.drawn_keyframes, self.last_map = len(poses), now
                self.drawing = self.worker.submit(build_map, poses, scans, self.slam.angles)

    def publish_map(self, grid) -> None:
        cells = np.full(grid.occupied.shape, -1, dtype=np.int8)
        cells[grid.free], cells[grid.occupied] = 0, 100
        message = OccupancyGrid()
        message.header.stamp, message.header.frame_id = self.get_clock().now().to_msg(), "map"
        message.info.resolution = grid.resolution
        message.info.height, message.info.width = cells.shape
        message.info.origin.position.x, message.info.origin.position.y = grid.origin
        message.info.origin.orientation.w = 1.0
        message.data = cells.ravel().tolist()
        self.map_publisher.publish(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live SLAM")
    parser.add_argument("--robot", default="evorobot", help="namespace of the robot")
    parser.add_argument("--scan", default="scan", help="topic of the lidar")
    parser.add_argument("--odom-frame", help="default: <robot>/odom")
    parser.add_argument("--map-interval", type=float, default=2.0, help="seconds between two maps, at least")
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    odom_frame = arguments.odom_frame or f"{arguments.robot}/odom"
    node = SlamNode(arguments.robot, arguments.scan, odom_frame, arguments.map_interval)
    try:
        spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.worker.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
