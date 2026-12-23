"""Lightweight 2D simulator with a lidar and drifting wheel odometry.

Needs only NumPy, so it runs without Isaac Sim, ROS 2 or a GPU. The true pose is always known, which
makes it possible to measure how well a SLAM or localization method works.

Poses are ``[x, y, yaw]`` in metres and radians, with x pointing forward and y pointing left.
"""

from .lidar import Lidar
from .motion import NOISE_PRESETS, OdometryNoise, OmniOdometry, WheelOdometry
from .recording import Recording
from .scenario import Scenario, ScenarioError, load_scenario, run_scenario
from .simulator import Simulator2D
from .world import GridWorld

__all__ = [
    "NOISE_PRESETS",
    "GridWorld",
    "Lidar",
    "OdometryNoise",
    "OmniOdometry",
    "Recording",
    "Scenario",
    "ScenarioError",
    "Simulator2D",
    "WheelOdometry",
    "load_scenario",
    "run_scenario",
]
