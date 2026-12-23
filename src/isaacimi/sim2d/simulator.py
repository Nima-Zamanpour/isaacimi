"""The 2D simulator: a disc-shaped differential drive robot in a grid world."""

from __future__ import annotations

import math

import numpy as np

from .lidar import Lidar
from .motion import OdometryNoise, WheelOdometry, move
from .world import GridWorld


class Simulator2D:
    """Moves a robot through a :class:`GridWorld`.

    ``pose`` is the true pose in the map frame. ``odom_pose`` is what the wheel odometry reports; it starts at
    zero, like on a real robot. The same seed always gives the same run.
    """

    def __init__(
        self,
        world: GridWorld,
        start: tuple[float, float, float],
        lidar: Lidar | None = None,
        noise: OdometryNoise | None = None,
        robot_radius: float = 0.3,
        seed: int = 0,
    ) -> None:
        self.world = world
        self.lidar = lidar or Lidar()
        self.robot_radius = robot_radius
        self.pose = np.array(start, dtype=float)
        self.time = 0.0
        self.collided = False
        if world.is_blocked(self.pose[0], self.pose[1], robot_radius):
            raise ValueError(f"The robot does not fit at its start position ({self.pose[0]:g}, {self.pose[1]:g})")

        # Separate random streams, so changing the odometry noise leaves the lidar noise as it was
        odometry_seed, lidar_seed = np.random.SeedSequence(seed).spawn(2)
        self._odometry = WheelOdometry(noise or OdometryNoise(), np.random.default_rng(odometry_seed))
        self._lidar_rng = np.random.default_rng(lidar_seed)

    @property
    def odom_pose(self) -> np.ndarray:
        return self._odometry.pose

    def step(self, linear: float, angular: float, dt: float) -> None:
        """Drive with a constant velocity command (m/s, rad/s) for dt seconds.

        The robot stops in front of obstacles and sets ``collided``. Its wheels do not slip when that happens.
        """
        # Steps of at most one cell, so that a fast robot cannot jump through a wall
        substeps = max(1, math.ceil(abs(linear) * dt / self.world.resolution))
        distance, turn = linear * dt / substeps, angular * dt / substeps
        self.collided = False
        for _ in range(substeps):
            pose = move(self.pose, distance, turn)
            if self.world.is_blocked(pose[0], pose[1], self.robot_radius):
                self.collided = True
                break
            self.pose = pose
            self._odometry.update(distance, turn)
        self.time += dt

    def scan(self) -> np.ndarray:
        """Take a lidar scan from the current true pose."""
        return self.lidar.scan(self.world, self.pose, self._lidar_rng)
