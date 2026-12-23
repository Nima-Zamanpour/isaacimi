"""Robot motion and wheel odometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def wrap_angle(angle):
    """Wrap an angle (or an array of angles) to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Express pose(s) b, given relative to pose a, in the frame that a is given in."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cos, sin = np.cos(a[..., 2]), np.sin(a[..., 2])
    return np.stack(
        [
            a[..., 0] + cos * b[..., 0] - sin * b[..., 1],
            a[..., 1] + sin * b[..., 0] + cos * b[..., 1],
            wrap_angle(a[..., 2] + b[..., 2]),
        ],
        axis=-1,
    )


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Express pose(s) b in the frame of pose(s) a, so that ``compose(a, relative(a, b))`` is b."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cos, sin = np.cos(a[..., 2]), np.sin(a[..., 2])
    dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
    return np.stack([cos * dx + sin * dy, -sin * dx + cos * dy, wrap_angle(b[..., 2] - a[..., 2])], axis=-1)


def move(pose: np.ndarray, distance: float, turn: float) -> np.ndarray:
    """Drive along an arc of the given length while turning by the given angle."""
    # np.sinc(x) is sin(pi x) / (pi x), so this also covers driving straight (turn = 0)
    chord = distance * np.sinc(turn / (2 * np.pi))
    step = np.array([chord * np.cos(turn / 2), chord * np.sin(turn / 2), turn])
    return compose(pose, step)


@dataclass(frozen=True)
class OdometryNoise:
    """How wheel odometry differs from the true motion.

    The random errors are given per square root of the distance or angle. Their variance then grows with the
    motion itself, so the drift does not depend on the simulation time step.
    """

    distance_std: float = 0.0  # m per sqrt(m)
    turn_std: float = 0.0  # rad per sqrt(rad)
    heading_std: float = 0.0  # rad per sqrt(m)
    distance_scale: float = 1.0  # systematic, e.g. a wrong wheel radius
    heading_bias: float = 0.0  # rad per m, systematic, e.g. wheels of different size


NOISE_PRESETS = {
    "none": OdometryNoise(),
    "low": OdometryNoise(0.01, 0.01, 0.003, 1.002, 0.001),
    "medium": OdometryNoise(0.02, 0.02, 0.008, 1.005, 0.004),
    "high": OdometryNoise(0.04, 0.04, 0.02, 1.01, 0.01),
}


class WheelOdometry:
    """Dead reckoning. Starts at zero and drifts away from the true pose."""

    def __init__(self, noise: OdometryNoise, rng: np.random.Generator) -> None:
        self.noise = noise
        self.pose = np.zeros(3)
        self._rng = rng

    def update(self, distance: float, turn: float) -> np.ndarray:
        """Add one true motion increment, as seen by the wheel encoders."""
        n = self.noise
        distance_std = n.distance_std * np.sqrt(abs(distance))
        turn_std = np.hypot(n.turn_std * np.sqrt(abs(turn)), n.heading_std * np.sqrt(abs(distance)))
        measured_distance = distance * n.distance_scale + self._rng.normal(0.0, distance_std)
        measured_turn = turn + distance * n.heading_bias + self._rng.normal(0.0, turn_std)
        self.pose = move(self.pose, measured_distance, measured_turn)
        return self.pose


class OmniOdometry:
    """Dead reckoning for a robot that can also drive sideways."""

    def __init__(self, noise: OdometryNoise, rng: np.random.Generator, pose=(0.0, 0.0, 0.0)) -> None:
        self.noise = noise
        self.pose = np.array(pose, dtype=float)
        self._rng = rng

    def update(self, motion: np.ndarray) -> np.ndarray:
        """Add one true motion (forwards, sideways, turn) and return it as seen by the wheel encoders."""
        n = self.noise
        motion = np.asarray(motion, dtype=float)
        distance, turn = float(np.hypot(*motion[:2])), float(motion[2])
        turn_std = np.hypot(n.turn_std * np.sqrt(abs(turn)), n.heading_std * np.sqrt(distance))
        moved = motion[:2] * n.distance_scale + self._rng.normal(0.0, n.distance_std * np.sqrt(np.abs(motion[:2])))
        measured = np.array([*moved, turn + distance * n.heading_bias + self._rng.normal(0.0, turn_std)])
        self.pose = compose(self.pose, measured)
        return measured
