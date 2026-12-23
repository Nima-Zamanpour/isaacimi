"""Simulated 2D lidar."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .world import GridWorld


def cast_rays(world: GridWorld, x: float, y: float, angles: np.ndarray, max_range: float) -> np.ndarray:
    """Exact distance from (x, y) to the first occupied cell along each angle, or ``inf`` if there is none.

    A ray can only enter a new cell by crossing a vertical or a horizontal grid line. All crossings of each kind
    are checked at once, which gives the same result as stepping from cell to cell but suits NumPy better.
    """
    # Work in cells. The free border lets rays that leave the map be looked up like any others.
    u = (x - world.origin[0]) / world.resolution
    v = (y - world.origin[1]) / world.resolution
    limit = max_range / world.resolution
    grid = np.pad(world.occupied, 1)

    if grid[_border_index(np.floor(v), grid.shape[0]), _border_index(np.floor(u), grid.shape[1])]:
        return np.zeros(len(angles))

    cos, sin = np.cos(angles), np.sin(angles)
    distance = np.minimum(
        _first_hit(grid, u, v, cos, sin, limit),  # vertical lines
        _first_hit(grid.T, v, u, sin, cos, limit),  # horizontal lines: same problem with x and y swapped
    )
    return distance * world.resolution


def _first_hit(grid: np.ndarray, u: float, v: float, du: np.ndarray, dv: np.ndarray, limit: float) -> np.ndarray:
    """Distance to the first occupied cell entered through a line of constant u."""
    du = np.where(np.abs(du) < 1e-12, 1e-12, du)[:, None]  # parallel rays: crossings end up beyond the limit
    k = np.arange(int(np.ceil(limit)) + 1)
    forward = du > 0
    lines = np.floor(u) + np.where(forward, k + 1, -k)
    t = (lines - u) / du
    cols = np.where(forward, lines, lines - 1)
    rows = np.floor(v + np.minimum(t, limit) * dv[:, None])

    hit = grid[_border_index(rows, grid.shape[0]), _border_index(cols, grid.shape[1])] & (t <= limit)
    first = hit.argmax(axis=1)
    beams = np.arange(len(hit))
    return np.where(hit[beams, first], t[beams, first], np.inf)


def _border_index(cells: np.ndarray, padded_size: int) -> np.ndarray:
    """Index into a grid with a one-cell border, sending everything outside the grid to the border."""
    return np.clip(cells + 1, 0, padded_size - 1).astype(int)


@dataclass(frozen=True)
class Lidar:
    """A lidar in the centre of the robot that measures all beams at the same instant."""

    num_beams: int = 360
    max_range: float = 12.0
    range_std: float = 0.01  # metres
    dropout: float = 0.0  # probability that a beam returns nothing

    @property
    def angles(self) -> np.ndarray:
        """Beam directions relative to the robot, counter-clockwise from the back."""
        return np.linspace(-np.pi, np.pi, self.num_beams, endpoint=False)

    def scan(self, world: GridWorld, pose: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Measure one range per beam. Beams without a return are ``inf``, as in a ROS ``LaserScan``."""
        x, y, yaw = pose
        ranges = cast_rays(world, x, y, yaw + self.angles, self.max_range)
        ranges = np.maximum(ranges + rng.normal(0.0, self.range_std, self.num_beams), 0.0)
        ranges[rng.random(self.num_beams) < self.dropout] = np.inf
        ranges[ranges > self.max_range] = np.inf
        return ranges
