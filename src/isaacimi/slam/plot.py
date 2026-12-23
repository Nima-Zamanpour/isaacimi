"""Figure that compares SLAM with plain odometry. Needs matplotlib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ..sim2d.motion import relative
from ..sim2d.plot import ODOM_COLOR, TEXT_COLOR, TRUE_COLOR, WALL_COLOR
from ..sim2d.recording import Recording
from ..sim2d.world import GridWorld
from .slam import Slam

SLAM_COLOR = "#00b894"


def plot_slam(recording: Recording, slam: Slam, grid: GridWorld, path: str | Path) -> None:
    """Save a figure with the map from odometry alone next to the map from SLAM, both in the SLAM map frame."""
    true = relative(recording.true_poses[0], recording.true_poses)
    odom, estimate = recording.odom_poses, slam.poses

    figure = Figure(figsize=(13, 5.6), layout="constrained")
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)
    points = recording.scan_points(odom, every=max(1, len(odom) // 200))
    left.scatter(*points.T, s=1.5, color=WALL_COLOR, linewidths=0, alpha=0.35, rasterized=True)
    rows, cols = np.nonzero(grid.occupied)
    walls = (np.stack([cols, rows], axis=-1) + 0.5) * grid.resolution + grid.origin
    right.scatter(*walls.T, s=1.5, marker="s", color=WALL_COLOR, linewidths=0, rasterized=True)

    for axes, poses, name, color in ((left, odom, "Odometry", ODOM_COLOR), (right, estimate, "SLAM", SLAM_COLOR)):
        error = np.linalg.norm(poses[-1, :2] - true[-1, :2])
        axes.plot(true[:, 0], true[:, 1], color=TRUE_COLOR, linewidth=5, alpha=0.4, label="True path")
        axes.plot(poses[:, 0], poses[:, 1], color=color, linewidth=2, linestyle="--", label=name)
        axes.plot(*poses[-1, :2], "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        axes.set_title(f"{name}: {error:.2f} m off at the end", loc="left", color=TEXT_COLOR)
        axes.set_aspect("equal")
        axes.set_xlabel("x [m]")
        axes.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("y [m]")
    handles = dict(zip(*reversed(left.get_legend_handles_labels())))
    handles.update(zip(*reversed(right.get_legend_handles_labels())))
    figure.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(path, dpi=130, bbox_inches="tight")
