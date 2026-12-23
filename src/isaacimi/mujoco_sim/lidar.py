"""Simulated lidar that measures the exact distance to the visual meshes."""

from __future__ import annotations

import mujoco
import numpy as np

from .robot import find_frame
from .usd_import import VISUAL_GROUP


class RayLidar:
    """A lidar fixed to a link or frame of a robot. It does not see the link that it is mounted on."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        parent_prim: str,
        translation=(0.0, 0.0, 0.0),
        rotation=(1.0, 0.0, 0.0, 0.0),
        num_beams: int = 1024,
        elevations=(0.0,),
        min_range: float = 0.1,
        max_range: float = 50.0,
        range_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self._model, self._data = model, data
        self._kind, self._index = find_frame(model, parent_prim)
        is_body = self._kind == mujoco.mjtObj.mjOBJ_BODY
        self._body = self._index if is_body else int(model.site_bodyid[self._index])
        self._translation = np.array(translation, dtype=float)
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, np.array(rotation, dtype=float) / np.linalg.norm(rotation))
        self._rotation = matrix.reshape(3, 3)

        self.angles = np.linspace(-np.pi, np.pi, num_beams, endpoint=False)
        self.elevations = np.asarray(elevations, dtype=float)
        self.min_range, self.max_range, self.range_std = min_range, max_range, range_std
        self._rng = np.random.default_rng(seed)
        up, around = np.meshgrid(self.elevations, self.angles, indexing="ij")
        self._directions = np.stack([np.cos(up) * np.cos(around), np.cos(up) * np.sin(around), np.sin(up)], axis=-1)
        self._groups = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self._groups[VISUAL_GROUP] = 1

    def scan(self) -> np.ndarray:
        """Measure one range per elevation and beam, ``inf`` where nothing was hit."""
        if self._kind == mujoco.mjtObj.mjOBJ_BODY:
            position, frame = self._data.xpos[self._index], self._data.xmat[self._index]
        else:
            position, frame = self._data.site_xpos[self._index], self._data.site_xmat[self._index]
        frame = frame.reshape(3, 3)
        origin = position + frame @ self._translation
        rays = self._directions.reshape(-1, 3) @ (frame @ self._rotation).T

        hits, distances = np.empty(len(rays), dtype=np.int32), np.empty(len(rays))
        mujoco.mj_multiRay(
            self._model, self._data, origin, rays.ravel(), self._groups, True, self._body,
            hits, distances, None, len(rays), self.max_range,
        )  # fmt: skip
        ranges = np.where(hits >= 0, distances, np.inf)
        if self.range_std > 0:
            ranges = ranges + self._rng.normal(0.0, self.range_std, len(ranges))
        ranges[(ranges < self.min_range) | (ranges > self.max_range)] = np.inf
        return ranges.reshape(self._directions.shape[:2])

    def points(self, ranges: np.ndarray) -> np.ndarray:
        """The hits of a scan as (N, 3) points in the frame of the sensor."""
        hit = np.isfinite(ranges)
        return self._directions[hit] * ranges[hit][:, None]
