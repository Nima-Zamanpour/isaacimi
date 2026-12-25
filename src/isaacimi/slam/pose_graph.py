"""Pose graph optimization: spread the error found by a loop closure over the whole trajectory."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from ..sim2d.motion import relative, wrap_angle


class PoseGraph:
    """Poses connected by relative measurements. The first pose stays where it is."""

    def __init__(self) -> None:
        self._from: list[int] = []
        self._to: list[int] = []
        self._measurements: list[np.ndarray] = []
        self._information: list[np.ndarray] = []
        self._robust: list[bool] = []

    def add_edge(self, i: int, j: int, measurement: np.ndarray, std: tuple[float, float], robust: bool = False) -> None:
        """Add a measurement of pose j in the frame of pose i, with its accuracy in metres and radians.

        Robust edges lose influence when they disagree with the rest of the graph, so that a single wrong loop
        closure cannot bend the map.
        """
        self._from.append(i)
        self._to.append(j)
        self._measurements.append(np.asarray(measurement, dtype=float))
        self._information.append(np.array([std[0], std[0], std[1]]) ** -2.0)
        self._robust.append(robust)

    def optimize(self, poses: np.ndarray, iterations: int = 20) -> np.ndarray:
        """Return the poses that agree best with all measurements, starting from the given poses (Gauss-Newton)."""
        poses = np.array(poses, dtype=float)
        if not self._from:
            return poses
        i, j = np.array(self._from), np.array(self._to)
        measurements, information = np.array(self._measurements), np.array(self._information)
        robust = np.array(self._robust)
        size = 3 * len(poses)
        # Each pose is only connected to a few others. So the matrix is almost empty, and its size may grow for hours.
        blocks = [(a, b) for a in (i, j) for b in (i, j)]
        axis = np.arange(3)
        rows = np.concatenate([np.broadcast_to(3 * a[:, None, None] + axis[:, None], (len(i), 3, 3)) for a, _ in blocks])
        cols = np.concatenate([np.broadcast_to(3 * b[:, None, None] + axis, (len(i), 3, 3)) for _, b in blocks])

        for _ in range(iterations):
            predicted = relative(poses[i], poses[j])
            error = predicted - measurements
            error[:, 2] = wrap_angle(error[:, 2])

            # Cauchy weights: 1 for a good edge, close to 0 for one that is many standard deviations off
            squared = (error**2 * information).sum(axis=1)
            weight = np.where(robust, 1 / (1 + squared / 9.0), 1.0)
            omega = information * weight[:, None]

            cos, sin = np.cos(poses[i, 2]), np.sin(poses[i, 2])
            jac_j = np.zeros((len(i), 3, 3))
            jac_j[:, 0, 0], jac_j[:, 0, 1] = cos, sin
            jac_j[:, 1, 0], jac_j[:, 1, 1] = -sin, cos
            jac_j[:, 2, 2] = 1.0
            jac_i = -jac_j
            jac_i[:, 0, 2], jac_i[:, 1, 2] = predicted[:, 1], -predicted[:, 0]

            gradient, values = np.zeros(size), []
            for a, jac_a in ((i, jac_i), (j, jac_j)):
                weighted = jac_a.transpose(0, 2, 1) * omega[:, None, :]
                np.add.at(gradient, 3 * a[:, None] + axis, np.einsum("nab,nb->na", weighted, error))
                values += [weighted @ jac_i, weighted @ jac_j]
            # csc_matrix adds up the values that belong to the same place
            hessian = csc_matrix((np.concatenate(values).ravel(), (rows.ravel(), cols.ravel())), (size, size))

            step = np.zeros(size)
            step[3:] = splu(hessian[3:, 3:]).solve(-gradient[3:])  # leaves out the fixed first pose
            poses += step.reshape(-1, 3)
            if np.abs(step).max() < 1e-6:
                break
        poses[:, 2] = wrap_angle(poses[:, 2])
        return poses
