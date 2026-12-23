#!/usr/bin/env python3
"""ROS 2 node that removes what a robot carries from its lidar scan.

The legs of a carried shelf move along with the robot. SLAM would draw them into the map again and again, and Nav2 would
see an obstacle right next to the robot. This node republishes scan as scan_filtered, without the points inside the
polygon on shelf_transport/load. An empty polygon means that the robot carries nothing.
"""

import argparse
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PolygonStamped
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from isaacimi.shelf_docking import inside_polygon, to_world
from isaacimi.ros_tools import yaw_of


class LoadFilter(Node):
    def __init__(self, robot: str) -> None:
        super().__init__(
            "load_filter",
            namespace=robot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.load = np.empty((0, 2))
        self.load_frame = ""
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(LaserScan, "scan_filtered", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PolygonStamped, "shelf_transport/load", self.on_load, latched)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)

    def on_load(self, message: PolygonStamped) -> None:
        self.load = np.array([[p.x, p.y] for p in message.polygon.points]).reshape(-1, 2)
        self.load_frame = message.header.frame_id

    def on_scan(self, message: LaserScan) -> None:
        if len(self.load):
            try:
                mount = self.tf_buffer.lookup_transform(self.load_frame, message.header.frame_id, rclpy.time.Time())
            except TransformException:
                return
            lidar = (mount.transform.translation.x, mount.transform.translation.y, yaw_of(mount.transform.rotation))
            ranges = np.array(message.ranges)
            angles = message.angle_min + message.angle_increment * np.arange(len(ranges))
            finite = np.isfinite(ranges)
            points = ranges[finite, None] * np.stack([np.cos(angles[finite]), np.sin(angles[finite])], axis=1)
            hidden = np.flatnonzero(finite)[inside_polygon(to_world(lidar, points), self.load)]
            # Values below range_min mean that nothing is known in this direction. inf would mean that it is free.
            ranges[hidden] = 0.0
            message.ranges = ranges.tolist()
        self.publisher.publish(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Remove a carried shelf from the lidar scan")
    parser.add_argument("--robot", default="evorobot", help="namespace of the robot")
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    node = LoadFilter(arguments.robot)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
