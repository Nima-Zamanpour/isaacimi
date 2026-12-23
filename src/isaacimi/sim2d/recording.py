"""Recorded runs: the input for SLAM and the ground truth to compare it with."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from .motion import compose


@dataclass(frozen=True)
class Recording:
    """One entry per lidar scan."""

    times: np.ndarray  # (N,) seconds
    true_poses: np.ndarray  # (N, 3) in the map frame
    odom_poses: np.ndarray  # (N, 3) in the odometry frame, which starts at zero
    scans: np.ndarray  # (N, B) metres, inf where nothing was hit
    angles: np.ndarray  # (B,) beam directions relative to the robot
    max_range: float

    def save(self, path: str | Path) -> None:
        """Write the recording to a compressed ``.npz`` file."""
        with open(path, "wb") as file:  # an open file stops NumPy from changing the file name
            np.savez_compressed(file, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: str | Path) -> Recording:
        with np.load(path) as data:
            values = {f.name: data[f.name] for f in fields(cls)}
        values["max_range"] = float(values["max_range"])
        return cls(**values)

    @property
    def aligned_odom_poses(self) -> np.ndarray:
        """Odometry moved into the map frame, so that it starts at the true start pose."""
        return compose(self.true_poses[0], self.odom_poses)

    @property
    def distance_travelled(self) -> float:
        return float(np.linalg.norm(np.diff(self.true_poses[:, :2], axis=0), axis=1).sum())

    def position_errors(self, poses: np.ndarray) -> np.ndarray:
        """Distance in metres between estimated poses in the map frame and the true poses, per scan."""
        return np.linalg.norm(np.asarray(poses)[:, :2] - self.true_poses[:, :2], axis=1)

    def scan_points(self, poses: np.ndarray, every: int = 1) -> np.ndarray:
        """Lidar hits of every n-th scan as (M, 2) points, placed using the given pose of each scan."""
        poses, scans = np.asarray(poses)[::every], self.scans[::every]
        hit = np.isfinite(scans)
        directions = poses[:, 2:3] + self.angles
        ranges = np.where(hit, scans, 0.0)
        x = poses[:, 0:1] + ranges * np.cos(directions)
        y = poses[:, 1:2] + ranges * np.sin(directions)
        return np.stack([x[hit], y[hit]], axis=-1)
