"""Scenarios: a YAML file with a map, a robot and the route it drives."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from cerberus import Validator

from .lidar import Lidar
from .motion import NOISE_PRESETS, wrap_angle
from .recording import Recording
from .simulator import Simulator2D
from .world import GridWorld

CONTROL_DT = 0.05  # seconds between velocity commands
WAYPOINT_TOLERANCE = 0.2  # metres

_POSITIVE = {"type": "float", "coerce": float, "min": 1e-6}
_NUMBER = {"type": "float", "coerce": float}

SCENARIO_SCHEMA = {
    "map": {"type": "string", "required": True},
    "start": {"type": "list", "items": [_NUMBER] * 3, "required": True},
    "waypoints": {
        "type": "list",
        "minlength": 1,
        "schema": {"type": "list", "items": [_NUMBER] * 2},
        "required": True,
    },
    "seed": {"type": "integer", "min": 0},
    "odometry_noise": {"type": "string", "allowed": list(NOISE_PRESETS)},
    "scan_period": _POSITIVE,
    "robot": {
        "type": "dict",
        "schema": {"radius": _POSITIVE, "max_speed": _POSITIVE, "max_turn_rate": _POSITIVE},
    },
    "lidar": {
        "type": "dict",
        "schema": {
            "num_beams": {"type": "integer", "min": 1},
            "max_range": _POSITIVE,
            "range_std": {**_NUMBER, "min": 0.0},
            "dropout": {**_NUMBER, "min": 0.0, "max": 1.0},
        },
    },
}


class ScenarioError(ValueError):
    """The scenario file is invalid, or the robot cannot drive its route."""


@dataclass(frozen=True)
class Scenario:
    world: GridWorld
    start: tuple[float, float, float]  # x, y in metres, yaw in radians
    waypoints: list[tuple[float, float]]
    lidar: Lidar = field(default_factory=Lidar)
    odometry_noise: str = "medium"  # a key of NOISE_PRESETS
    seed: int = 0
    scan_period: float = 0.1  # seconds
    robot_radius: float = 0.3
    max_speed: float = 1.0  # m/s
    max_turn_rate: float = 1.0  # rad/s


def load_scenario(path: str | Path) -> Scenario:
    """Load a scenario file. The map path is relative to the file, and the start yaw is given in degrees."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ScenarioError(f"Invalid YAML in {path}: {e}") from e
    if not isinstance(data, dict):
        raise ScenarioError(f"{path} must contain a YAML mapping")
    validator = Validator(SCENARIO_SCHEMA)
    if not validator.validate(data):
        raise ScenarioError(f"Invalid scenario {path}: {validator.errors}")
    data = validator.document

    x, y, yaw_deg = data["start"]
    robot = data.get("robot", {})
    optional = {key: data[key] for key in ("odometry_noise", "seed", "scan_period") if key in data}
    optional.update({key: robot[key] for key in ("max_speed", "max_turn_rate") if key in robot})
    if "radius" in robot:
        optional["robot_radius"] = robot["radius"]
    return Scenario(
        world=GridWorld.from_map_yaml(path.parent / data["map"]),
        start=(x, y, math.radians(yaw_deg)),
        waypoints=[tuple(waypoint) for waypoint in data["waypoints"]],
        lidar=Lidar(**data.get("lidar", {})),
        **optional,
    )


def drive_command(pose: np.ndarray, target: tuple[float, float], max_speed: float, max_turn_rate: float):
    """Velocity command (linear, angular) towards a target. The robot slows down while it faces away from it."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    heading_error = wrap_angle(math.atan2(dy, dx) - pose[2])
    # Cubed so that the robot mostly turns on the spot instead of cutting corners
    linear = max_speed * max(0.0, math.cos(heading_error)) ** 3
    angular = float(np.clip(3.0 * heading_error, -max_turn_rate, max_turn_rate))
    return linear, angular


def run_scenario(scenario: Scenario) -> Recording:
    """Drive the route and record a scan every ``scan_period`` seconds.

    The robot is steered with its true pose, so the route is the same for every noise level and seed.
    """
    sim = Simulator2D(
        scenario.world,
        scenario.start,
        scenario.lidar,
        NOISE_PRESETS[scenario.odometry_noise],
        scenario.robot_radius,
        scenario.seed,
    )
    times, true_poses, odom_poses, scans = [], [], [], []

    def record() -> None:
        times.append(sim.time)
        true_poses.append(sim.pose)
        odom_poses.append(sim.odom_pose)
        scans.append(sim.scan())

    record()
    steps = 0
    steps_per_scan = max(1, round(scenario.scan_period / CONTROL_DT))
    for target in scenario.waypoints:
        distance = math.dist(sim.pose[:2], target)
        # Enough for turning around and driving there slowly; only a robot that circles its target needs longer
        deadline = sim.time + 10.0 + 2 * math.pi / scenario.max_turn_rate + 3.0 * distance / scenario.max_speed
        while math.dist(sim.pose[:2], target) > WAYPOINT_TOLERANCE:
            sim.step(*drive_command(sim.pose, target, scenario.max_speed, scenario.max_turn_rate), CONTROL_DT)
            if sim.collided:
                x, y = sim.pose[:2]
                raise ScenarioError(f"The robot hit an obstacle at ({x:.2f}, {y:.2f}) on its way to {target}")
            if sim.time > deadline:
                raise ScenarioError(f"The robot could not reach waypoint {target}")
            steps += 1
            if steps % steps_per_scan == 0:
                record()

    return Recording(
        times=np.array(times),
        true_poses=np.array(true_poses),
        odom_poses=np.array(odom_poses),
        scans=np.array(scans, dtype=np.float32),
        angles=scenario.lidar.angles,
        max_range=scenario.lidar.max_range,
    )
