#!/usr/bin/env python3
"""ROS 2 node that carries shelves: lower the robot, drive under a shelf, lift it, drive to its new place, put it down.

The evorobot must be running, e.g. with examples/blueprints/evorobot_shelf_transport.yaml. Move one shelf and exit:

    python3 examples/nodes/shelf_transport_node.py --shelf 2.35 0.23 0 --to 3.45 -2.77 0

Without --shelf, the node waits for jobs on the topic shelf_transport/job, a PoseArray in the odom frame with the
shelf first, its new place last, and points to pass in between. x points along the short side of the shelf.
"""

import argparse
import math
import sys
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import Buffer, TransformException, TransformListener

from isaacimi.shelf_docking import find_shelf, in_front, is_blocked, to_local, to_world, turned_like, wrap

LIFT_JOINTS = ["base_link_2_back_pndlm_link", "base_link_2_front_pndlm_link"]
RAISED, LOWERED = 0.0, 1.5  # rad

ROBOT_SIZE = (0.39, 0.25)  # half the length and width in metres
SHELF_SIZE = (0.40, 0.47)  # of the shelf together with the robot below it
STAGING_DISTANCE = 1.2  # from the centre of the shelf, where the robot stops to look at it

FAST, LOADED, CAREFUL = (0.6, 0.8), (0.4, 0.5), (0.2, 0.3)  # m/s and rad/s
BRAKING = 0.25  # m/s^2


class JobFailed(Exception):
    pass


class ShelfTransport(Node):
    def __init__(self, robot: str) -> None:
        super().__init__(
            "shelf_transport",
            namespace=robot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.poses = deque(maxlen=200)  # (time, x, y, yaw) from the odometry
        self.points = np.empty((0, 2))  # last scan in the odom frame
        self.sensor = np.zeros(2)
        self.scan_count = 0
        self.lift = None  # joint angles
        self.footprint = ROBOT_SIZE
        self.job = None  # generator that does one step at a time
        self.result = None  # of the last job, True or False

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(Odometry, "odom", self.on_odometry, 50)
        self.create_subscription(LaserScan, "scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", self.on_joints, 10)
        self.create_subscription(PoseArray, "shelf_transport/job", self.on_job, 1)
        self.velocity_publisher = self.create_publisher(Twist, "cmd_vel", 1)
        self.lift_publisher = self.create_publisher(Float64MultiArray, "lift_cmd", 1)
        self.shelf_publisher = self.create_publisher(PoseStamped, "shelf_transport/shelf", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status_publisher = self.create_publisher(String, "shelf_transport/status", latched)
        self.create_timer(0.05, self.tick)
        self.say("waiting for a job")

    # Inputs

    def on_odometry(self, message: Odometry) -> None:
        position, q = message.pose.pose.position, message.pose.pose.orientation
        self.poses.append((seconds(message.header.stamp), position.x, position.y, yaw_of(q)))

    def on_scan(self, message: LaserScan) -> None:
        if not self.poses or seconds(message.header.stamp) < self.poses[0][0]:
            return
        try:
            mount = self.tf_buffer.lookup_transform("base_link", message.header.frame_id, rclpy.time.Time()).transform
        except TransformException:
            return
        # Where the robot was when it measured the scan
        history = np.array(self.poses)
        at = min(np.searchsorted(history[:, 0], seconds(message.header.stamp)), len(history) - 1)
        pose = history[at, 1:]
        lidar = (mount.translation.x, mount.translation.y, yaw_of(mount.rotation))

        ranges = np.array(message.ranges)
        angles = message.angle_min + message.angle_increment * np.arange(len(ranges))
        hit = np.isfinite(ranges)
        local = ranges[hit, None] * np.stack([np.cos(angles[hit]), np.sin(angles[hit])], axis=1)
        self.points = to_world(pose, to_world(lidar, local))
        self.sensor = to_world(pose, [lidar[:2]])[0]
        self.scan_count += 1

    def on_joints(self, message: JointState) -> None:
        if all(name in message.name for name in LIFT_JOINTS):
            self.lift = np.array([message.position[message.name.index(name)] for name in LIFT_JOINTS])

    def on_job(self, message: PoseArray) -> None:
        poses = [np.array([p.position.x, p.position.y, yaw_of(p.orientation)]) for p in message.poses]
        if len(poses) < 2:
            self.get_logger().error("A job needs at least two poses: the shelf and its new place")
        elif self.job is not None:
            self.get_logger().error("Still busy with another shelf")
        else:
            self.start(poses[0], poses[1:-1], poses[-1])

    # Outputs

    def say(self, status: str) -> None:
        self.get_logger().info(status)
        self.status_publisher.publish(String(data=status))

    def move(self, forwards: float = 0.0, sideways: float = 0.0, turning: float = 0.0) -> None:
        message = Twist()
        message.linear.x, message.linear.y, message.angular.z = float(forwards), float(sideways), float(turning)
        self.velocity_publisher.publish(message)

    # The job. Every ``yield`` waits for the next control step.

    def start(self, shelf, via, goal) -> None:
        self.result = None
        self.job = self.transport(shelf, via, goal)

    def tick(self) -> None:
        if self.job is None:
            return
        try:
            next(self.job)
        except StopIteration:
            self.finish(True, "done")
        except JobFailed as error:
            self.finish(False, f"failed: {error}")

    def finish(self, result: bool, status: str) -> None:
        self.move()
        self.job, self.result = None, result
        self.say(status)

    def transport(self, shelf, via, goal):
        self.footprint = ROBOT_SIZE
        yield from self.wait_until(lambda: self.poses and self.scan_count and self.lift is not None, 20, "sensor data")

        self.say("driving to the shelf")
        # Enter from the side that is closer
        position = self.pose[:2]
        flipped = np.array([shelf[0], shelf[1], wrap(shelf[2] + math.pi)])
        shelf = min(shelf, flipped, key=lambda s: np.linalg.norm(in_front(s, STAGING_DISTANCE)[:2] - position))
        yield from self.set_lift(RAISED)
        yield from self.drive_to(in_front(shelf, STAGING_DISTANCE), FAST)

        self.say("looking for its legs")
        shelf = yield from self.look_for(shelf)
        yield from self.drive_to(in_front(shelf, STAGING_DISTANCE), CAREFUL)

        self.say("lowering")
        yield from self.set_lift(LOWERED)

        self.say("driving under the shelf")
        shelf = yield from self.drive_under(shelf)

        self.say("lifting")
        yield from self.set_lift(RAISED)
        # Where the shelf is on the robot. This stays the same until it is put down.
        load = to_local(self.pose, [shelf[:2]])[0], wrap(shelf[2] - self.pose[2])

        self.say("carrying")
        self.footprint = SHELF_SIZE
        yield from self.drive_to(in_front(shelf, STAGING_DISTANCE), LOADED)
        for point in via:
            yield from self.drive_to([*point[:2], self.pose[2]], LOADED)
        goal = turned_like(goal, self.pose[2] + load[1])
        yaw = goal[2] - load[1]
        target = np.array([*(goal[:2] - to_world((0, 0, yaw), [load[0]])[0]), yaw])
        # Turn before the last stretch, there may be little space next to the new place
        yield from self.drive_to([*in_front(target, STAGING_DISTANCE)[:2], yaw], LOADED)
        yield from self.drive_to(target, CAREFUL)

        self.say("putting it down")
        yield from self.set_lift(LOWERED)
        self.footprint = ROBOT_SIZE

        self.say("leaving")
        yield from self.drive_to(in_front(self.pose, STAGING_DISTANCE), CAREFUL)
        yield from self.set_lift(RAISED)
        found = find_shelf(self.points, self.sensor, goal)
        if found is None:
            raise JobFailed("the shelf is not where it was put down")
        self.show(found)
        self.say(
            f"the shelf is {100 * np.linalg.norm(found[:2] - goal[:2]):.1f} cm and "
            f"{math.degrees(abs(wrap(found[2] - goal[2]))):.1f} degrees from its goal"
        )

    # Steps of the job

    @property
    def pose(self) -> np.ndarray:
        return np.array(self.poses[-1][1:])

    @property
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until(self, condition, timeout: float, what: str):
        start = self.now
        while not condition():
            if self.now - start > timeout:
                raise JobFailed(f"timeout while waiting for {what}")
            yield

    def set_lift(self, angle: float):
        self.move()

        def arrived() -> bool:
            self.lift_publisher.publish(Float64MultiArray(data=[angle, angle]))
            return np.abs(self.lift - angle).max() < 0.03

        yield from self.wait_until(arrived, 20, "the lift")

    def look_for(self, shelf):
        """Average the pose of the shelf over a few scans."""
        found, start, last = [], self.now, self.scan_count
        while len(found) < 5:
            if self.now - start > 5:
                raise JobFailed(f"no shelf near x={shelf[0]:.2f}, y={shelf[1]:.2f}")
            if self.scan_count != last:
                last = self.scan_count
                pose = find_shelf(self.points, self.sensor, shelf)
                if pose is not None:
                    found.append(pose)
            yield
        result = np.median(found, axis=0)
        self.show(result)
        self.get_logger().info(
            f"Shelf found at x={result[0]:.3f}, y={result[1]:.3f}, {math.degrees(result[2]):.1f} degrees, "
            f"{100 * np.linalg.norm(result[:2] - shelf[:2]):.0f} cm from where it should be"
        )
        return result

    def drive_under(self, shelf):
        """Drive to the centre of the shelf, and keep measuring where that is on the way."""
        shelf, last = np.array(shelf), self.scan_count
        for _ in self.drive_to(shelf, CAREFUL):  # drive_to follows changes of this array
            if self.scan_count != last:
                last = self.scan_count
                seen = find_shelf(self.points, self.sensor, shelf, max_offset=0.1, max_turn=math.radians(8))
                if seen is not None:
                    shelf[:2] += 0.2 * (seen[:2] - shelf[:2])
                    shelf[2] = wrap(shelf[2] + 0.2 * wrap(seen[2] - shelf[2]))
                    self.show(shelf)
            yield
        return shelf

    def drive_to(self, target, limits, patience: float = 30.0):
        """Drive straight to a pose. Stops when something is in the way, and gives up if it stays there."""
        max_speed, max_turn_rate = limits
        blocked_since = None
        deadline = self.now + 120
        settled = 0
        while settled < 5:
            offset = to_local(self.pose, [target[:2]])[0]
            distance = float(np.linalg.norm(offset))
            turn = wrap(target[2] - self.pose[2])
            settled = settled + 1 if distance < 0.01 and abs(turn) < math.radians(0.7) else 0

            speed = min(max_speed, math.sqrt(2 * BRAKING * distance), 1.5 * distance)
            turn_rate = math.copysign(min(max_turn_rate, 1.5 * abs(turn)), turn)
            look_ahead = min(distance, speed**2 / (2 * BRAKING) + 0.15)
            if distance > 0.02 and is_blocked(to_local(self.pose, self.points), self.footprint, offset, look_ahead):
                speed = turn_rate = 0.0
                if blocked_since is None:
                    blocked_since = self.now
                    self.say("waiting, something is in the way")
                elif self.now - blocked_since > patience:
                    raise JobFailed("something is in the way")
            elif blocked_since is not None:
                blocked_since = None
                self.say("the way is free again")
            if self.now > deadline:
                raise JobFailed("the robot does not reach its target")
            self.move(*(offset / max(distance, 1e-6) * speed), turn_rate)
            yield
        self.move()

    def show(self, shelf) -> None:
        message = PoseStamped()
        message.header.stamp, message.header.frame_id = self.get_clock().now().to_msg(), "odom"
        message.pose = to_message(shelf)
        self.shelf_publisher.publish(message)


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def yaw_of(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_message(pose) -> Pose:
    message = Pose()
    message.position.x, message.position.y = float(pose[0]), float(pose[1])
    message.orientation.w, message.orientation.z = math.cos(pose[2] / 2), math.sin(pose[2] / 2)
    return message


def main() -> int:
    parser = argparse.ArgumentParser(description="Carry shelves with the evorobot")
    parser.add_argument("--robot", default="evorobot", help="namespace of the robot")
    parser.add_argument("--shelf", nargs=3, type=float, metavar=("X", "Y", "DEG"), help="roughly where the shelf is")
    parser.add_argument("--to", nargs=3, type=float, metavar=("X", "Y", "DEG"), help="where to put it")
    parser.add_argument("--via", nargs=2, type=float, action="append", default=[], metavar=("X", "Y"))
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if (arguments.shelf is None) != (arguments.to is None):
        parser.error("--shelf and --to belong together")

    rclpy.init()
    node = ShelfTransport(arguments.robot)
    try:
        if arguments.shelf:
            shelf, goal = (np.array([x, y, math.radians(yaw)]) for x, y, yaw in (arguments.shelf, arguments.to))
            node.start(shelf, [np.array(point) for point in arguments.via], goal)
            while node.result is None:
                rclpy.spin_once(node)
            return 0 if node.result else 1
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        if rclpy.ok():
            node.move()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
