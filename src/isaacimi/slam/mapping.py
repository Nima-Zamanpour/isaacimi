"""Occupancy grid mapping with known poses."""

from __future__ import annotations

import numpy as np

from ..sim2d.world import GridWorld

HIT, MISS = 0.85, -0.4  # change in log-odds when a beam ends in a cell or passes through it
LIMIT = 5.0  # keeps old measurements from outweighing all new ones
OCCUPIED, FREE = 0.6, -0.6  # log-odds from which a cell counts as occupied or free


def build_map(poses: np.ndarray, scans: np.ndarray, angles: np.ndarray, resolution: float = 0.05) -> GridWorld:
    """Combine scans taken at the given poses into an occupancy grid.

    Beams without a return are left out, because they may also be dropouts that say nothing about free space.
    """
    poses, scans = np.asarray(poses, dtype=float), np.asarray(scans, dtype=float)
    hit = np.isfinite(scans)
    if not hit.any():
        raise ValueError("The scans contain no lidar hits")
    directions = poses[:, 2:3] + angles
    cos, sin = np.cos(directions), np.sin(directions)
    ranges = np.where(hit, scans, 0.0)
    end_x, end_y = poses[:, 0:1] + ranges * cos, poses[:, 1:2] + ranges * sin

    margin = 5 * resolution
    origin = np.floor(np.array([end_x.min() - margin, end_y.min() - margin]) / resolution) * resolution
    cols = int((end_x.max() + margin - origin[0]) / resolution) + 1
    rows = int((end_y.max() + margin - origin[1]) / resolution) + 1
    log_odds = np.zeros(rows * cols)

    def cells(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ((y - origin[1]) / resolution).astype(int) * cols + ((x - origin[0]) / resolution).astype(int)

    for k in range(len(poses)):
        beams = hit[k]
        ends = np.unique(cells(end_x[k, beams], end_y[k, beams]))
        # Points every half cell along each beam, up to its end
        along = np.arange(0.0, ranges[k].max(), resolution / 2)
        reached = along < ranges[k, beams][:, None]
        x = (poses[k, 0] + along * cos[k, beams][:, None])[reached]
        y = (poses[k, 1] + along * sin[k, beams][:, None])[reached]
        passed = np.zeros(len(log_odds), dtype=bool)
        passed[cells(x, y)] = True
        passed[ends] = False  # a hit counts more than another beam of the same scan passing by
        log_odds[passed] += MISS
        log_odds[ends] += HIT
        np.clip(log_odds, -LIMIT, LIMIT, out=log_odds)

    log_odds = log_odds.reshape(rows, cols)
    return GridWorld(log_odds > OCCUPIED, log_odds < FREE, resolution, (float(origin[0]), float(origin[1])))
