"""Plugins for a conveyor from a URDF file, and for a camera above it. They need the MuJoCo backend."""

import numpy as np
from builtin_interfaces.msg import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool, Float64
from std_srvs.srv import Trigger

from isaacimi.robot_plugin import ImiRobotPlugin


class ConveyorPlugin(ImiRobotPlugin):
    """Drives the belts, and publishes whether something interrupts the light barriers."""

    def on_plugin_load(self, belts: list, barriers: dict, acceleration: float = 1.0):
        """``belts`` are links marked with ``<belt>`` in the URDF file. They run along their x axis.

        The speed in m/s comes from ``<belt>/speed``. ``barriers`` are the lengths of the light beams in metres, by
        link. A beam starts at its link and points along x. It publishes on ``<barrier>/blocked``.
        """
        self.commands, self.speeds = dict.fromkeys(belts, 0.0), dict.fromkeys(belts, 0.0)
        self.barriers, self.acceleration, self.last_time = barriers, acceleration, 0.0
        for belt in belts:
            self.ros_node.create_subscription(
                Float64, f"{belt}/speed", lambda message, belt=belt: self.commands.update({belt: message.data}), 1
            )
        self.publishers = {name: self.ros_node.create_publisher(Bool, f"{name}/blocked", 1) for name in barriers}

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        step = self.acceleration * (simulation_time - self.last_time)
        self.last_time = simulation_time
        for belt, command in self.commands.items():
            change = float(np.clip(command - self.speeds[belt], -step, step))
            if change:
                self.speeds[belt] += change
                robot.set_belt_velocity(belt, [self.speeds[belt], 0, 0])
        if time_step_index % 2 == 0:
            for name, length in self.barriers.items():
                self.publishers[name].publish(Bool(data=robot.is_beam_blocked(name, length)))


class CameraPlugin(ImiRobotPlugin):
    """Takes a colour and a depth picture whenever the service ``capture`` is called."""

    def on_plugin_load(self, link: str, frame_id: str, width: int = 640, height: int = 480, field_of_view: float = 45):
        self.link, self.frame_id, self.size, self.field_of_view = link, frame_id, (width, height), field_of_view
        self.requested, self.camera = False, None
        self.ros_node.create_service(Trigger, "capture", self._on_request)
        self.color = self.ros_node.create_publisher(Image, "color", 1)
        self.depth = self.ros_node.create_publisher(Image, "depth", 1)
        self.info = self.ros_node.create_publisher(CameraInfo, "camera_info", 1)

    def _on_request(self, request, response):
        self.requested = response.success = True
        return response

    def set_up_scene(self, robot, scene) -> None:
        self.scene = scene

    def pre_physics_step(self, robot, time_step_index, simulation_time) -> None:
        if not self.requested:
            return
        self.requested = False
        if self.camera is None:  # only now, because OpenGL belongs to one thread
            from isaacimi.mujoco_sim.camera import DepthCamera

            path = f"{robot.prim_path}/{self.link}"
            self.camera = DepthCamera(self.scene.model, self.scene.data, path, *self.size, self.field_of_view)
        color, depth = self.camera.capture()

        info = CameraInfo(width=self.size[0], height=self.size[1], distortion_model="plumb_bob", d=[0.0] * 5)
        info.k = self.camera.matrix.ravel().tolist()
        info.r = np.eye(3).ravel().tolist()
        info.p = np.hstack([self.camera.matrix, np.zeros((3, 1))]).ravel().tolist()
        messages = [
            (self.info, info),
            (self.color, _to_image(color, "rgb8")),
            (self.depth, _to_image(depth.astype(np.float32), "32FC1")),
        ]
        for publisher, message in messages:
            message.header.frame_id = self.frame_id
            message.header.stamp = Time(sec=int(simulation_time), nanosec=int(simulation_time % 1 * 1e9))
            publisher.publish(message)

    def cleanup(self, scene) -> None:
        if self.camera is not None:
            self.camera.close()


def _to_image(pixels: np.ndarray, encoding: str) -> Image:
    height, width = pixels.shape[:2]
    image = Image(height=height, width=width, encoding=encoding, step=pixels.nbytes // height)
    image.data = pixels.tobytes()
    return image
