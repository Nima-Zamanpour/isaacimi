"""Finds a shelf by its four legs in a lidar scan, and checks whether the way is free. Needs only NumPy."""

from __future__ import annotations

import math

import numpy as np

from .sim2d.motion import compose

# Centres of the legs of the shelves in shelf_group.usd. x is the short side, a robot enters along it.
LEGS = np.array([[-0.315, -0.43], [-0.315, 0.43], [0.315, -0.43], [0.315, 0.43]])
LEG_WIDTH = 0.042


def wrap(angle: float) -> float:
    return math.remainder(angle, 2 * math.pi)


def to_world(pose, points) -> np.ndarray:
    """Transform (N, 2) points from the frame of a pose (x, y, yaw) into the frame the pose is given in."""
    cos, sin = math.cos(pose[2]), math.sin(pose[2])
    return np.asarray(points) @ np.array([[cos, sin], [-sin, cos]]) + np.asarray(pose[:2])


def to_local(pose, points) -> np.ndarray:
    """The opposite of ``to_world``."""
    cos, sin = math.cos(pose[2]), math.sin(pose[2])
    return (np.asarray(points) - np.asarray(pose[:2])) @ np.array([[cos, -sin], [sin, cos]])


def find_legs(points: np.ndarray, sensor: np.ndarray) -> np.ndarray:
    """Centres of all narrow objects in a scan. The points must be in the order of the scan."""
    if len(points) == 0:
        return np.empty((0, 2))
    gaps = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > 0.06) + 1
    groups = np.split(points, gaps)
    if len(groups) > 1 and np.linalg.norm(points[0] - points[-1]) <= 0.06:
        groups[0] = np.concatenate([groups.pop(), groups[0]])  # the scan starts in the middle of an object
    legs = []
    for group in groups:
        if len(group) >= 2 and np.ptp(group, axis=0).max() < 3 * LEG_WIDTH:
            middle = group.mean(axis=0)
            away = middle - sensor
            # The lidar only sees the front of a leg, its centre is a bit further away
            legs.append(middle + away / np.linalg.norm(away) * 0.35 * LEG_WIDTH)
    return np.array(legs).reshape(-1, 2)


def find_shelf(
    points: np.ndarray, sensor: np.ndarray, expected, max_offset: float = 0.5, max_turn: float = math.radians(30)
) -> np.ndarray | None:
    """Find the pose (x, y, yaw) of a shelf near the expected one, or None if fewer than three legs are visible.

    Every pair of legs with a fitting distance gives a guess for the pose. The guess that explains most legs wins.
    """
    expected = np.asarray(expected, dtype=float)
    legs = find_legs(points, sensor)
    legs = legs[np.linalg.norm(legs - expected[:2], axis=1) < max_offset + np.linalg.norm(LEGS[0]) + 0.1]
    best, best_score = None, (2, 0.0)
    for i in range(len(legs)):
        for j in range(len(legs)):
            for a in range(4):
                for b in range(4):
                    seen, model = legs[j] - legs[i], LEGS[b] - LEGS[a]
                    if i == j or a == b or abs(np.linalg.norm(seen) - np.linalg.norm(model)) > 0.05:
                        continue
                    yaw = math.atan2(seen[1], seen[0]) - math.atan2(model[1], model[0])
                    if abs(wrap(yaw - expected[2])) > max_turn:
                        continue
                    centre = (legs[i] + legs[j]) / 2 - to_world((0, 0, yaw), (LEGS[a] + LEGS[b]) / 2)
                    if np.linalg.norm(centre - expected[:2]) > max_offset:
                        continue
                    distances = np.linalg.norm(to_world((*centre, yaw), LEGS)[:, None] - legs[None], axis=2)
                    matched = distances.min(axis=1) < 0.06
                    score = (int(matched.sum()), -float(distances.min(axis=1)[matched].sum()))
                    if score > best_score:
                        best, best_score = _fit(LEGS[matched], legs[distances.argmin(axis=1)[matched]]), score
    return best


def _fit(model: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """The pose that moves the model points as close as possible to the seen ones."""
    a, b = model - model.mean(axis=0), seen - seen.mean(axis=0)
    yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    return np.array([*(seen.mean(axis=0) - to_world((0, 0, yaw), model.mean(axis=0))), yaw])


def turned_like(pose, yaw: float) -> np.ndarray:
    """A shelf looks the same from both sides. Return its pose with the yaw that is closer to the given one."""
    x, y, own = pose
    return np.array([x, y, own if abs(wrap(own - yaw)) <= math.pi / 2 else wrap(own + math.pi)])


def in_front(shelf, distance: float) -> np.ndarray:
    """The pose on the axis of a shelf, facing it, from which a robot can drive under it."""
    return compose(np.asarray(shelf, dtype=float), np.array([-distance, 0.0, 0.0]))


def inside_polygon(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Which of the (N, 2) points lie inside a convex polygon, whose corners go around in either direction."""
    edges = np.roll(corners, -1, axis=0) - corners
    offsets = points[:, None] - corners[None]
    sides = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    return (sides >= 0).all(axis=1) | (sides <= 0).all(axis=1)


def is_blocked(points: np.ndarray, half_size, direction, distance: float, margin: float = 0.03) -> bool:
    """Whether something is in the way of a rectangle that moves straight ahead.

    Args:
        points: scan in the frame of the robot
        half_size: half the length and width of the robot, or of what it carries
        direction: direction of travel in the frame of the robot
        distance: how far to look ahead
    """
    size = np.asarray(half_size) + margin
    direction = np.asarray(direction, dtype=float)
    length = np.linalg.norm(direction)
    if length < 1e-6 or len(points) == 0:
        return False
    outside = points[(np.abs(points) > size).any(axis=1)]  # points inside belong to the load
    steps = np.linspace(0, distance, max(2, math.ceil(distance / 0.03)))[1:, None, None] * direction / length
    return bool((np.abs(outside - steps) < size).all(axis=2).any())
