"""Simulated colour and depth camera."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .robot import find_frame


class DepthCamera:
    """A camera fixed to a link. As usual for cameras in ROS, z points along the view and x to the right.

    It draws with OpenGL. Without a window, set the environment variable MUJOCO_GL=egl.
    """

    def __init__(self, model, data, parent_prim: str, width: int = 640, height: int = 480, field_of_view: float = 45):
        """``field_of_view`` is the vertical angle in degrees."""
        self._data = data
        self._kind, self._index = find_frame(model, parent_prim)
        self._renderer = mujoco.Renderer(model, height, width)
        self._half_height = math.tan(math.radians(field_of_view) / 2)
        focal_length = height / 2 / self._half_height
        self.matrix = np.array(
            [[focal_length, 0, (width - 1) / 2], [0, focal_length, (height - 1) / 2], [0, 0, 1]], dtype=float
        )

    def capture(self) -> tuple[np.ndarray, np.ndarray]:
        """The colour image (height, width, 3) and the distance along the view in metres (height, width)."""
        if self._kind == mujoco.mjtObj.mjOBJ_BODY:
            position, frame = self._data.xpos[self._index], self._data.xmat[self._index]
        else:
            position, frame = self._data.site_xpos[self._index], self._data.site_xmat[self._index]
        frame = frame.reshape(3, 3)

        self._renderer.update_scene(self._data)
        for eye in self._renderer.scene.camera:
            eye.pos, eye.forward, eye.up = position, frame[:, 2], -frame[:, 1]
            top = self._half_height * eye.frustum_near
            eye.frustum_bottom, eye.frustum_top, eye.frustum_center = -top, top, 0.0
            eye.frustum_width = 0.0  # from the shape of the image
        color = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        try:
            depth = self._renderer.render().copy()
        finally:
            self._renderer.disable_depth_rendering()
        return color, depth

    def close(self) -> None:
        self._renderer.close()
