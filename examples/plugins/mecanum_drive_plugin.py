import numpy as np
from geometry_msgs.msg import Twist

from isaacimi.robot_plugin import ImiRobotPlugin


class MecanumDrivePlugin(ImiRobotPlugin):
    """Drives a robot in any direction with limited force, so that it can carry a load. Needs the MuJoCo backend.

    CmdVelKinematicPlugin moves the robot in jumps instead, and whatever lies on top would stay behind.
    """

    def on_plugin_load(
        self,
        wheel_links: list,
        topic_name: str = "cmd_vel",
        max_force: float = 300.0,
        max_torque: float = 100.0,
        max_acceleration: float = 0.5,
        max_turn_acceleration: float = 1.0,
        timeout: float = 0.5,
    ):
        """
        Args:
            wheel_links: names of the links that touch the ground
            max_force: N, what the wheels can transfer to the ground
            max_acceleration: m/s^2, low enough that the load does not slip
            timeout: s, the robot stops when it gets no commands for this long
        """
        self.wheel_links = list(wheel_links)
        self.max_force, self.max_torque = float(max_force), float(max_torque)
        self.limits = np.array([max_acceleration, max_acceleration, max_turn_acceleration], dtype=float)
        self.timeout = float(timeout)
        self.command = np.zeros(3)  # forwards, sideways, turning
        self.velocity = np.zeros(3)
        self.command_age = 0.0
        self._last_time = None
        self.ros_node.create_subscription(Twist, topic_name, self._on_twist, 1)

    def _on_twist(self, message: Twist) -> None:
        self.command = np.array([message.linear.x, message.linear.y, message.angular.z])
        self.command_age = 0.0

    def initialize(self, robot) -> None:
        robot.make_frictionless(self.wheel_links)

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        dt = 0.0 if self._last_time is None else simulation_time - self._last_time
        self._last_time = simulation_time
        self.command_age += dt
        if self.command_age > self.timeout:
            self.command = np.zeros(3)
        self.velocity += np.clip(self.command - self.velocity, -self.limits * dt, self.limits * dt)
        robot.drive_base(self.velocity, self.max_force, self.max_torque)
