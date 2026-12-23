"""Scan matching: find the pose at which a lidar scan fits best onto points that are already mapped."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..sim2d.motion import wrap_angle


def transform(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Move (M, 2) points from the frame of a pose into the frame the pose is given in."""
    cos, sin = np.cos(pose[2]), np.sin(pose[2])
    return points @ np.array([[cos, sin], [-sin, cos]]) + pose[:2]


@dataclass(frozen=True)
class ScanPoints:
    """The hits of one scan in the robot frame, with the direction in which each of them can be matched.

    A point on a wall only says how far away the wall is, not where along the wall the robot is. Without this, the
    newly visible part of a wall is pulled back to the end of the part that is already mapped, and corridors come
    out too short.
    """

    points: np.ndarray  # (M, 2)
    projections: np.ndarray  # (M, 2, 2) onto the wall normal, or the identity where there is no straight wall
    outline: np.ndarray  # (K, 2) the points, plus the walls between neighbouring points filled in

    NEIGHBOURS = 3  # beams on each side used to find the wall direction
    MAX_GAP = 0.5  # metres; neighbours further away belong to something else
    STRAIGHTNESS = 0.1  # largest ratio of the variance across and along a wall
    FILL_STEP = 0.04  # metres between the filled in points

    @classmethod
    def from_scan(cls, scan: np.ndarray, angles: np.ndarray) -> ScanPoints:
        hit = np.isfinite(scan)
        ranges = np.where(hit, scan, 0.0)
        beams = np.stack([ranges * np.cos(angles), ranges * np.sin(angles)], axis=-1)

        # Next to a corner, only the neighbours on one side are on the same wall
        n = cls.NEIGHBOURS
        wall, normal = cls._find_walls(beams, hit, np.arange(-n, n + 1))
        for side in (np.arange(-n, 1), np.arange(0, n + 1)):
            side_wall, side_normal = cls._find_walls(beams, hit, side)
            use = side_wall & ~wall
            wall, normal = wall | use, np.where(use[:, None], side_normal, normal)

        projections = np.where(wall[:, None, None], normal[:, :, None] * normal[:, None, :], np.eye(2))
        return cls(beams[hit], projections[hit], cls._fill_walls(beams, hit, wall, normal))

    @classmethod
    def _find_walls(cls, beams: np.ndarray, hit: np.ndarray, window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fit a line to the neighbours of each beam. Returns whether they form a wall, and its normal."""
        near = (np.arange(len(beams))[:, None] + window) % len(beams)
        offsets = beams[near] - beams[:, None]
        used = hit[near] & hit[:, None] & (np.linalg.norm(offsets, axis=-1) < cls.MAX_GAP)
        count = used.sum(axis=1)
        mean = (offsets * used[..., None]).sum(axis=1) / np.maximum(count, 1)[:, None]
        centred = (offsets - mean[:, None]) * used[..., None]
        variances, axes = np.linalg.eigh(np.einsum("nki,nkj->nij", centred, centred))
        # The first axis belongs to the smaller variance
        return (count >= 3) & (variances[:, 0] < cls.STRAIGHTNESS * variances[:, 1]), axes[:, :, 0]

    @classmethod
    def _fill_walls(cls, beams: np.ndarray, hit: np.ndarray, wall: np.ndarray, normal: np.ndarray) -> np.ndarray:
        """Add points between neighbouring hits on the same wall, so that later scans see a line and not dots."""
        following = np.roll(np.arange(len(beams)), -1)
        gap = beams[following] - beams
        length = np.linalg.norm(gap, axis=1)
        off_wall = np.maximum(np.abs((gap * normal).sum(axis=1)), np.abs((gap * normal[following]).sum(axis=1)))
        same_wall = wall & wall[following] & (length < cls.MAX_GAP) & (off_wall < 0.1)

        fractions = np.arange(cls.FILL_STEP, cls.MAX_GAP, cls.FILL_STEP) / np.maximum(length, 1e-9)[:, None]
        filled = (beams[:, None] + fractions[..., None] * gap[:, None])[same_wall[:, None] & (fractions < 1)]
        return np.concatenate([beams[hit], filled])

    def __len__(self) -> int:
        return len(self.points)


class LikelihoodField:
    """A grid that is 1 at the mapped points and falls off like a Gaussian with the distance to the nearest one.

    Each cell keeps the average position of its points. Rounding them to the cell centre instead would shift walls
    by up to half a cell, always in the same direction, and make the robot drift.
    """

    def __init__(self, points: np.ndarray, sigma: float, resolution: float = 0.05) -> None:
        reach = int(np.ceil(3 * sigma / resolution))
        self.resolution = resolution
        self.origin = points.min(axis=0) - (reach + 2) * resolution  # leaves an empty border
        cols, rows = ((points - self.origin) / resolution).astype(np.intp).T
        shape = (rows.max() + reach + 3, cols.max() + reach + 3)

        cells, cell_of_point, count = np.unique(rows * shape[1] + cols, return_inverse=True, return_counts=True)
        x, y = (np.bincount(cell_of_point, weights=axis) / count for axis in points.T)
        rows, cols = np.divmod(cells, shape[1])
        dx = x - self.origin[0] - (cols + 0.5) * resolution  # from the cell centre to the average point
        dy = y - self.origin[1] - (rows + 0.5) * resolution

        values = np.zeros(shape[0] * shape[1])
        for row_shift in range(-reach, reach + 1):
            for col_shift in range(-reach, reach + 1):
                squared = (col_shift * resolution - dx) ** 2 + (row_shift * resolution - dy) ** 2
                target = cells + row_shift * shape[1] + col_shift  # no duplicates, because the cells are unique
                values[target] = np.maximum(values[target], np.exp(-0.5 * squared / sigma**2))
        self.values = values.reshape(shape)

    def nearest(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Value of the cell that contains each point, 0 outside the grid."""
        rows, cols = self.values.shape
        col = np.clip((x - self.origin[0]) / self.resolution, 0, cols - 1).astype(np.intp)
        row = np.clip((y - self.origin[1]) / self.resolution, 0, rows - 1).astype(np.intp)
        return self.values[row, col]  # the border cells are 0

    def interpolate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bilinear value (M,) and gradient (M, 2) at each point, 0 outside the grid."""
        rows, cols = self.values.shape
        u, v = ((points - self.origin) / self.resolution - 0.5).T  # cell centres are at whole numbers
        inside = (u >= 0) & (v >= 0) & (u < cols - 1) & (v < rows - 1)
        u, v = np.where(inside, u, 0.0), np.where(inside, v, 0.0)
        col, row = u.astype(np.intp), v.astype(np.intp)
        fu, fv = u - col, v - row
        m00, m01 = self.values[row, col], self.values[row, col + 1]
        m10, m11 = self.values[row + 1, col], self.values[row + 1, col + 1]
        value = (1 - fv) * ((1 - fu) * m00 + fu * m01) + fv * ((1 - fu) * m10 + fu * m11)
        du = (1 - fv) * (m01 - m00) + fv * (m11 - m10)
        dv = (1 - fu) * (m10 - m00) + fu * (m11 - m01)
        return value * inside, np.stack([du * inside, dv * inside], axis=-1) / self.resolution


@dataclass(frozen=True)
class Match:
    pose: np.ndarray
    score: float  # mean field value of the scan points: 1 is a perfect fit


class ScanMatcher:
    """Matches scans against one set of reference points."""

    COARSE_SIGMA = 0.2  # metres; forgiving, used to get close
    FINE_SIGMA = 0.06  # metres; precise, used at the end

    def __init__(self, reference: np.ndarray) -> None:
        self._coarse = LikelihoodField(reference, self.COARSE_SIGMA, resolution=0.1)
        self._fine = LikelihoodField(reference, self.FINE_SIGMA)

    def refine(self, scan: ScanPoints, guess: np.ndarray, prior_std: tuple[float, float] | None = None) -> Match:
        """Improve a pose that is already close, by Gauss-Newton on the coarse and then the fine field.

        ``prior_std`` (metres, radians) says how far to trust the guess. It keeps the pose in place in directions
        that the scan says nothing about, such as along a bare corridor.
        """
        prior = np.zeros(3) if prior_std is None else np.array([prior_std[0], prior_std[0], prior_std[1]]) ** -2.0
        pose = np.array(guess, dtype=float)
        for field in (self._coarse, self._fine):
            pose = self._gauss_newton(field, scan, pose, guess, prior)
        return Match(pose, float(self._fine.interpolate(transform(pose, scan.points))[0].mean()))

    @staticmethod
    def _gauss_newton(field, scan, pose, guess, prior, iterations: int = 15) -> np.ndarray:
        # A field value of 1 - e differs from a perfect fit by e. Its square is weighted against the prior.
        weight = 1 / 0.3**2
        # Small compared with the information from a normal scan. It only prevents large steps where the field is flat.
        damping = np.array([0.03, 0.03, 0.01]) ** -2.0
        for _ in range(iterations):
            world = transform(pose, scan.points)
            value, gradient = field.interpolate(world)
            # Turn the gradient into the robot frame, keep the part across the wall, and turn it back
            cos, sin = np.cos(pose[2]), np.sin(pose[2])
            rotation = np.array([[cos, -sin], [sin, cos]])
            gradient = np.einsum("nij,nj->ni", scan.projections, gradient @ rotation) @ rotation.T
            offset = world - pose[:2]
            turn = gradient[:, 1] * offset[:, 0] - gradient[:, 0] * offset[:, 1]
            jacobian = np.column_stack([gradient, turn])
            error = pose - guess
            error[2] = wrap_angle(error[2])
            information = weight * jacobian.T @ jacobian + np.diag(prior + damping)
            step = np.linalg.solve(information, weight * jacobian.T @ (1 - value) - prior * error)
            # The field is only locally smooth, so do not jump further than its width
            step *= min(1.0, 0.2 / max(np.hypot(step[0], step[1]), 1e-12), 0.1 / max(abs(step[2]), 1e-12))
            pose = pose + step
            if np.abs(step).max() < 1e-5:
                break
        pose[2] = wrap_angle(pose[2])
        return pose

    def search(self, scan: ScanPoints, guess: np.ndarray, distance: float, angle: float) -> Match:
        """Find the best pose within a distance and angle of the guess by trying all of them, then refine it."""
        points = scan.points[:: max(1, len(scan) // 120)]
        step = 0.2
        shifts = np.arange(-np.ceil(distance / step), np.ceil(distance / step) + 1) * step
        dx, dy = (grid.ravel()[:, None] for grid in np.meshgrid(shifts, shifts))
        best_score, best_pose = -1.0, np.array(guess, dtype=float)
        angle_step = np.radians(1.5)
        for turn in np.arange(-np.ceil(angle / angle_step), np.ceil(angle / angle_step) + 1) * angle_step:
            x, y = transform(np.array([guess[0], guess[1], guess[2] + turn]), points).T
            scores = self._coarse.nearest(x + dx, y + dy).mean(axis=1)
            k = scores.argmax()
            if scores[k] > best_score:
                best_score = scores[k]
                best_pose = np.array([guess[0] + dx[k, 0], guess[1] + dy[k, 0], guess[2] + turn])
        return self.refine(scan, best_pose)
