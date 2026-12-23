"""Figure of a recorded run. Needs matplotlib."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .recording import Recording
from .world import GridWorld

TRUE_COLOR = "#257de0"
ODOM_COLOR = "#f47230"
WALL_COLOR = "#666666"
TEXT_COLOR = "#191919"


def plot_recording(recording: Recording, world: GridWorld, path: str | Path) -> None:
    """Save a figure with the true map and paths next to the map that odometry alone would give."""
    odom = recording.aligned_odom_poses
    true = recording.true_poses
    final_error = recording.position_errors(odom)[-1]

    figure = Figure(figsize=(13, 5.6), layout="constrained")
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)

    rows, cols = np.nonzero(world.occupied)
    walls = np.stack([cols, rows], axis=-1) * world.resolution + world.origin + world.resolution / 2
    left.scatter(*walls.T, s=1.5, marker="s", color=WALL_COLOR, linewidths=0, rasterized=True)
    left.set_title("Simulated world", loc="left", color=TEXT_COLOR)

    points = recording.scan_points(odom, every=max(1, len(odom) // 200))
    right.scatter(*points.T, s=1.5, color=WALL_COLOR, linewidths=0, alpha=0.35, rasterized=True)
    right.set_title(
        f"Lidar scans placed with odometry only: {final_error:.2f} m off after {recording.distance_travelled:.0f} m",
        loc="left",
        color=TEXT_COLOR,
    )

    for axes in (left, right):
        axes.plot(true[:, 0], true[:, 1], color=TRUE_COLOR, linewidth=2, label="True path")
        axes.plot(odom[:, 0], odom[:, 1], color=ODOM_COLOR, linewidth=2, linestyle="--", label="Odometry")
        for poses, color in ((true, TRUE_COLOR), (odom, ODOM_COLOR)):
            axes.plot(*poses[-1, :2], "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=2)
        axes.set_aspect("equal")
        axes.set_xlabel("x [m]")
        axes.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("y [m]")
    figure.legend(*left.get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    figure.savefig(path, dpi=130, bbox_inches="tight")
