#!/usr/bin/env python3
"""ROS 2 node that carries shelves: lower the robot, drive under a shelf, lift it, drive to its new place, put it down.

The evorobot must be running, e.g. with examples/blueprints/evorobot_shelf_transport.yaml. Move one shelf and exit:

    python3 examples/nodes/shelf_transport_node.py --shelf 2.35 0.23 0 --to 3.45 -2.77 0

The robot drives in straight lines and trusts its odometry. With --nav2, it plans its way around obstacles, and all
poses are in the map frame of SLAM. This needs examples/launch/nav2_evorobot.launch.py.

Without --shelf, the node waits for jobs on the topic shelf_transport/job, a PoseArray in the odom frame (or map, with
--nav2) with the shelf first, its new place last, and points to pass in between. x points along the short side of the
shelf.
"""

import argparse
import math
import sys
from collections import deque

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Point32, Polygon, PolygonStamped, Pose, PoseArray, PoseStamped, Twist
from nav_msgs.msg import Odometry
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import SpeedLimit
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState, LaserScan
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from isaacimi.ros_tools import yaw_of
from isaacimi.shelf_docking import find_shelf, in_front, is_blocked, to_local, to_world, turned_like, wrap
from isaacimi.sim2d.motion import compose, relative

LIFT_JOINTS = ["base_link_2_back_pndlm_link", "base_link_2_front_pndlm_link"]
RAISED, LOWERED = 0.0, 1.5  # rad

ROBOT_SIZE = (0.39, 0.25)  # half the length and width in metres
SHELF_SIZE = (0.40, 0.47)  # of the shelf together with the robot below it
STAGING_DISTANCE = 1.2  # from the centre of the shelf, where the robot stops to look at it

FAST, LOADED, CAREFUL = (0.6, 0.8), (0.4, 0.5), (0.2, 0.3)  # m/s and rad/s
BRAKING = 0.25  # m/s^2
CLOSE, HESITATION = 0.3, 4.0  # m and s, then the robot drives the rest of the way to a goal of Nav2 itself


class JobFailed(Exception):
    pass


class ShelfTransport(Node):
    """Works in the odom frame, which never jumps. Poses of a job are in ``self.frame`` and are converted when needed."""

    def __init__(self, robot: str, nav2: bool = False) -> None:
        super().__init__(
            "shelf_transport",
            namespace=robot,
            parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)],
        )
        self.frame = "map" if nav2 else "odom"
        self.navigator = Navigator(self) if nav2 else None
        self.odom_frame, self.base_frame = "odom", "base_link"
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
        self.odom_frame, self.base_frame = message.header.frame_id, message.child_frame_id
        position, q = message.pose.pose.position, message.pose.pose.orientation
        self.poses.append((seconds(message.header.stamp), position.x, position.y, yaw_of(q)))

    def on_scan(self, message: LaserScan) -> None:
        if not self.poses or seconds(message.header.stamp) < self.poses[0][0]:
            return
        try:
            mount = self.look_up(self.base_frame, message.header.frame_id)
        except TransformException:
            return
        # Where the robot was when it measured the scan
        history = np.array(self.poses)
        at = min(np.searchsorted(history[:, 0], seconds(message.header.stamp)), len(history) - 1)
        pose = history[at, 1:]

        ranges = np.array(message.ranges)
        angles = message.angle_min + message.angle_increment * np.arange(len(ranges))
        hit = np.isfinite(ranges)
        local = ranges[hit, None] * np.stack([np.cos(angles[hit]), np.sin(angles[hit])], axis=1)
        self.points = to_world(pose, to_world(mount, local))
        self.sensor = to_world(pose, [mount[:2]])[0]
        self.scan_count += 1

    def look_up(self, target: str, source: str) -> np.ndarray:
        """The latest pose (x, y, yaw) of one frame in another."""
        found = self.tf_buffer.lookup_transform(target, source, rclpy.time.Time()).transform
        return np.array([found.translation.x, found.translation.y, yaw_of(found.rotation)])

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
        if self.navigator:
            self.navigator.cancel()
        self.move()
        self.job, self.result = None, result
        self.say(status)

    def transport(self, shelf, via, goal):
        self.footprint = ROBOT_SIZE
        yield from self.wait_until(lambda: self.poses and self.scan_count and self.lift is not None, 20, "sensor data")
        if self.navigator:
            yield from self.wait_until(self.navigator.is_ready, 60, "SLAM and Nav2")
            # The lidar looks below shelves and does not see their boards. The lowered robot fits under them.
            self.say("lowering")
            yield from self.set_lift(LOWERED)
            yield from self.navigator.set_load(None)
        else:
            yield from self.set_lift(RAISED)

        self.say("driving to the shelf")
        sides = self.both_sides(shelf)
        shelf = yield from self.travel(sides, [in_front(side, STAGING_DISTANCE) for side in sides], FAST)

        self.say("looking for its legs")
        shelf = yield from self.look_for(self.to_odom(shelf))
        yield from self.drive_to(in_front(shelf, STAGING_DISTANCE), CAREFUL)

        if not self.navigator:
            self.say("lowering")
            yield from self.set_lift(LOWERED)

        self.say("driving under the shelf")
        shelf = yield from self.drive_under(shelf)

        self.say("lifting")
        yield from self.set_lift(RAISED)
        # Where the shelf is on the robot. This stays the same until it is put down.
        load = relative(self.pose, shelf)

        self.say("carrying")
        self.footprint = SHELF_SIZE
        if self.navigator:
            yield from self.navigator.set_load(load)
        yield from self.drive_to(in_front(shelf, STAGING_DISTANCE), LOADED)
        for point in via:
            point = np.array([*point[:2], self.own_pose[2]])
            yield from self.travel([point], [point], LOADED)
        if self.navigator:
            goals = self.both_sides(goal)
        else:
            goals = [turned_like(goal, self.own_pose[2] + load[2])]
        # Where the robot has to be for the shelf to be at its goal
        targets = [compose(side, relative(load, np.zeros(3))) for side in goals]
        # Turn before the last stretch, there may be little space next to the new place
        target = yield from self.travel(targets, [in_front(side, STAGING_DISTANCE) for side in targets], LOADED)
        yield from self.drive_to(lambda: self.to_odom(target), CAREFUL)

        self.say("putting it down")
        yield from self.set_lift(LOWERED)
        self.footprint = ROBOT_SIZE
        if self.navigator:
            yield from self.navigator.set_load(None)

        self.say("leaving")
        yield from self.drive_to(in_front(self.pose, STAGING_DISTANCE), CAREFUL)
        yield from self.set_lift(RAISED)
        goal = self.to_odom(turned_like(goal, target[2] + load[2]))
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
    def correction(self) -> np.ndarray:
        """Pose of the odom frame in the frame of the job: how much SLAM has corrected the odometry."""
        return self.look_up(self.frame, self.odom_frame) if self.navigator else np.zeros(3)

    @property
    def own_pose(self) -> np.ndarray:
        """Pose of the robot in the frame of the job."""
        return compose(self.correction, self.pose)

    def to_odom(self, pose) -> np.ndarray:
        """Convert a pose of the job. The result changes a little whenever SLAM corrects the odometry."""
        return relative(self.correction, pose)

    def both_sides(self, shelf) -> list:
        """A robot can enter a shelf from two sides. Returns its pose for both, the closer side first."""
        position = self.own_pose[:2]
        flipped = np.array([shelf[0], shelf[1], wrap(shelf[2] + math.pi)])
        return sorted(
            (np.array(shelf), flipped),
            key=lambda side: np.linalg.norm(in_front(side, STAGING_DISTANCE)[:2] - position),
        )

    def travel(self, options: list, poses: list, limits):
        """Drive to one of several poses in the frame of the job. Returns the option that belongs to it.

        Without Nav2, this is always the first one. With it, the others are for when there is no way to the first.
        """
        if self.navigator is None:
            yield from self.drive_to(poses[0], limits)
            return options[0]
        for _ in range(3):
            for option, pose in zip(options, poses):
                if (yield from self.navigator.go_to(pose, limits[0])):
                    # Nav2 stops up to 30 cm away
                    yield from self.drive_to(lambda: self.to_odom(pose), CAREFUL)  # noqa: B023
                    return option
            # It may be a short problem: someone in the way, or SLAM that lags behind for a moment
            self.say("waiting, Nav2 found no way")
            yield from self.pause(5)
        raise JobFailed("Nav2 found no way")

    @property
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def wait_until(self, condition, timeout: float, what: str):
        start = self.now
        while not condition():
            if self.now - start > timeout:
                raise JobFailed(f"timeout while waiting for {what}")
            yield

    def pause(self, duration: float):
        end = self.now + duration
        while self.now < end:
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
                expected = compose(self.correction, shelf)
                raise JobFailed(f"no shelf near x={expected[0]:.2f}, y={expected[1]:.2f}")
            if self.scan_count != last:
                last = self.scan_count
                pose = find_shelf(self.points, self.sensor, shelf)
                if pose is not None:
                    found.append(pose)
            yield
        result = np.median(found, axis=0)
        self.show(result)
        x, y, yaw = compose(self.correction, result)
        self.get_logger().info(
            f"Shelf found at x={x:.3f}, y={y:.3f}, {math.degrees(yaw):.1f} degrees, "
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
        """Drive straight to a pose in the odom frame. Stops when something is in the way, gives up if it stays there.

        The target can be a function, if it may change on the way.
        """
        get_target = target if callable(target) else lambda: target
        max_speed, max_turn_rate = limits
        blocked_since = None
        deadline = self.now + 120
        settled = 0
        while settled < 5:
            target = get_target()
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
        message.header.stamp, message.header.frame_id = self.get_clock().now().to_msg(), self.odom_frame
        message.pose = to_message(shelf)
        self.shelf_publisher.publish(message)


class Navigator:
    """Sends the robot to places with Nav2, and tells Nav2 what it carries."""

    def __init__(self, node: ShelfTransport) -> None:
        self.node = node
        self.goal = None  # handle of the goal that Nav2 is working on
        self.close_since = None  # when the robot came close to its goal
        self.client = ActionClient(node, NavigateToPose, "navigate_to_pose")
        self.limit_publisher = node.create_publisher(SpeedLimit, "speed_limit", 1)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.load_publisher = node.create_publisher(PolygonStamped, "shelf_transport/load", latched)
        costmaps = ("local_costmap", "global_costmap")
        self.footprint_publishers = [node.create_publisher(Polygon, f"{name}/footprint", 1) for name in costmaps]
        self.keepout_switches = [
            node.create_client(SetBool, f"{name}/keepout_filter/toggle_filter") for name in costmaps
        ]

    def is_ready(self) -> bool:
        return (
            self.node.tf_buffer.can_transform("map", self.node.odom_frame, rclpy.time.Time())
            and all(switch.service_is_ready() for switch in self.keepout_switches)
            and self.client.server_is_ready()
        )

    def set_load(self, load):
        """Tell Nav2 how large the robot is now. ``load`` is the pose of the shelf on the robot, or None."""
        robot = Polygon(points=rectangle((0, 0, 0), ROBOT_SIZE))
        shelf = Polygon(points=[] if load is None else rectangle(load, SHELF_SIZE))
        message = PolygonStamped(polygon=shelf)
        message.header.stamp, message.header.frame_id = self.node.get_clock().now().to_msg(), self.node.base_frame
        self.load_publisher.publish(message)
        for publisher in self.footprint_publishers:
            publisher.publish(robot if load is None else shelf)
        # A shelf does not fit under the racks, but the lidar only sees their posts
        for switch in self.keepout_switches:
            answer = switch.call_async(SetBool.Request(data=load is not None))
            yield from self.node.wait_until(answer.done, 10, "the keep-out map of Nav2")
            if not answer.result().success:
                raise JobFailed("Nav2 did not switch its keep-out map")

    def go_to(self, pose, max_speed: float):
        """Drive to a pose in the map. Returns whether the robot has arrived."""
        self.limit_publisher.publish(SpeedLimit(percentage=True, speed_limit=100 * max_speed / FAST[0]))
        request = NavigateToPose.Goal()
        request.pose.header.frame_id, request.pose.pose = "map", to_message(pose)
        answer = self.client.send_goal_async(request)
        yield from self.node.wait_until(answer.done, 10, "Nav2")
        if not answer.result().accepted:
            return False
        self.goal, self.close_since = answer.result(), None
        result = self.goal.get_result_async()
        yield from self.node.wait_until(lambda: result.done() or self.hesitates(pose), 300, "Nav2 to arrive")
        if not result.done():
            self.cancel()
            return True
        self.goal = None
        return result.result().status == GoalStatus.STATUS_SUCCEEDED

    def hesitates(self, pose) -> bool:
        """Whether the robot has been close to its goal for a while, but Nav2 is not content.

        Its controller sometimes stays a little too far away, or does not turn if the robot looks exactly backwards,
        because both directions are equally good then.
        """
        if np.linalg.norm(self.node.own_pose[:2] - pose[:2]) > CLOSE:
            self.close_since = None
        elif self.close_since is None:
            self.close_since = self.node.now
        return self.close_since is not None and self.node.now - self.close_since > HESITATION

    def cancel(self) -> None:
        if self.goal is not None:
            self.goal.cancel_goal_async()
            self.goal = None


def rectangle(pose, half_size) -> list:
    corners = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * half_size
    return [Point32(x=float(x), y=float(y)) for x, y in to_world(pose, corners)]


def seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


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
    parser.add_argument("--nav2", action="store_true", help="plan the way with Nav2 and use the position from SLAM")
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    if (arguments.shelf is None) != (arguments.to is None):
        parser.error("--shelf and --to belong together")

    rclpy.init()
    node = ShelfTransport(arguments.robot, arguments.nav2)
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
            node.finish(False, "stopped")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
