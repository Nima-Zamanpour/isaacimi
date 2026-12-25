"""Plugins for robot arms. They need the MuJoCo backend."""

import numpy as np
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from isaacimi.robot_plugin import ImiRobotPlugin


class JointCommandPlugin(ImiRobotPlugin):
    """Follows joint positions from a topic, e.g. from ros2_control with ``joint_state_topic_hardware_interface``.

    Commands arrive as steps, and not at a steady rate. As the controller of a real arm, this plugin turns them into a
    smooth motion. Without this, the jolts shake things off a suction cup.
    """

    def on_plugin_load(
        self, topic_name: str = "joint_commands", start_positions: dict | None = None, smoothing: float = 0.03
    ):
        """``start_positions`` are the angles of the joints at the start, by name. The others start at 0.

        ``smoothing`` is a time in seconds. The arm follows its commands with twice this delay.
        """
        self.start_positions, self.smoothing = dict(start_positions or {}), smoothing
        self.command = None
        self.ros_node.create_subscription(JointState, topic_name, self._on_command, 1)

    def _on_command(self, message: JointState) -> None:
        self.command = message

    def initialize(self, robot) -> None:
        self.goals = np.zeros(robot.num_dof)
        for name, position in self.start_positions.items():
            self.goals[robot.get_dof_index(name)] = position
        self.positions, self.velocities = self.goals.copy(), np.zeros(robot.num_dof)
        self.last_time = 0.0
        robot.set_joint_positions(self.positions)

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        command, self.command = self.command, None
        if command is not None:
            for name, position in zip(command.name, command.position):
                if np.isfinite(position):
                    self.goals[robot.get_dof_index(name)] = position

        # Exact solution of a critically damped spring that pulls the targets to the goals
        step, self.last_time = simulation_time - self.last_time, simulation_time
        error, rate = self.positions - self.goals, 1.0 / self.smoothing
        change = (self.velocities + rate * error) * step
        decay = np.exp(-rate * step)
        self.positions = self.goals + (error + change) * decay
        self.velocities = (self.velocities - rate * change) * decay
        robot.set_joint_targets(positions=self.positions, velocities=self.velocities)


class SuctionPlugin(ImiRobotPlugin):
    """Switches a suction cup with a service, and publishes whether it holds something."""

    HEARTBEAT = 0.1  # s, how often it reports if nothing changes

    def on_plugin_load(self, link: str, service_name: str = "suction", topic_name: str = "holding"):
        self.link, self.on = link, False
        self.reported = None, 0.0  # whether it held something, and when that was published
        self.ros_node.create_service(SetBool, service_name, self._on_request)
        self.publisher = self.ros_node.create_publisher(Bool, topic_name, 10)

    def _on_request(self, request, response):
        self.on = request.data
        response.success = True
        return response

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        robot.set_suction(self.link, self.on)
        holding, (before, time) = robot.is_holding(self.link), self.reported
        if holding != before or simulation_time - time >= self.HEARTBEAT - 1e-6:
            self.reported = holding, simulation_time
            self.publisher.publish(Bool(data=holding))


class TruePositionPlugin(ImiRobotPlugin):
    """Publishes where objects really are, to check the result of a task. A real robot cannot know this."""

    def on_plugin_load(self, objects: dict, frame_id: str = "world"):
        """``objects`` are prim paths by name. The centre of mass is published on ``true_position/<name>``.

        A path that ends with ``/*`` stands for all bodies there. They are called ``<name><last part of the path>``.
        """
        self.objects, self.frame_id = dict(objects), frame_id

    def initialize(self, robot) -> None:
        for name, path in list(self.objects.items()):
            if path.endswith("/*"):
                del self.objects[name]
                self.objects.update({name + found.rpartition("/")[2]: found for found in robot.find_bodies(path[:-1])})
        self.publishers = {
            name: self.ros_node.create_publisher(PointStamped, f"true_position/{name}", 1) for name in self.objects
        }

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        if time_step_index % 10:
            return
        for name, path in self.objects.items():
            message = PointStamped()
            message.header.frame_id = self.frame_id
            message.header.stamp = Time(sec=int(simulation_time), nanosec=int(simulation_time % 1 * 1e9))
            position = robot.get_center_of_mass(path)
            message.point.x, message.point.y, message.point.z = map(float, position)
            self.publishers[name].publish(message)
