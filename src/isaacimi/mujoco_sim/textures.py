"""Textures from image files. The materials of USD files often refer to images that are not there, and URDF has only colours.

A blueprint can name a file such as this one in ``scene/textures``:

    sky: {top: [0.6, 0.7, 0.8], bottom: [0.9, 0.9, 0.9]}
    textures:
      - match: MI_Floor.*          # name of a material, or path of a shape
        file: concrete.png         # next to this file
        size: 3.0                  # metres that one image covers
        color: [0.7, 0.7, 0.7]     # instead of the colour of the model

The first entry that fits a shape counts. Images are multiplied with the colour, so most of them are light grey.
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
import yaml


class Textures:
    def __init__(self, spec: mujoco.MjSpec, path: str | None) -> None:
        self._spec, self._entries = spec, []
        if path is None:
            return
        settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for i, entry in enumerate(settings["textures"]):
            image = (Path(path).parent / entry["file"]).resolve()
            if not image.is_file():
                raise FileNotFoundError(f"{path} asks for a texture that does not exist: {image}")
            texture, material = f"texture_{image.stem}", f"material_{i}"
            if not any(known.name == texture for known in spec.textures):
                spec.add_texture(name=texture, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(image))
            made = spec.add_material(name=material, rgba=[1, 1, 1, 1], texrepeat=[1 / entry["size"]] * 2)
            made.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture
            color = [*entry["color"], 1.0] if "color" in entry else None
            self._entries.append((re.compile(entry["match"]), material, color))
        if "sky" in settings:
            spec.add_texture(
                name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                rgb1=settings["sky"]["top"], rgb2=settings["sky"]["bottom"], width=256, height=1536,
            )  # fmt: skip

    def find(self, color, *names: str) -> dict:
        """The settings that give a shape its texture, or an empty dictionary if none is meant for these names."""
        for pattern, material, own_color in self._entries:
            if any(pattern.fullmatch(name) for name in names):
                return {"material": material, "rgba": own_color or color}
        return {}


def project_from_sides(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Texture coordinates in metres for the corners of all triangles, each seen along its main direction."""
    corners = vertices[faces]
    normals = np.abs(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    kept_axes = np.array([[1, 2], [0, 2], [0, 1]])[normals.argmax(axis=1)]
    return np.take_along_axis(corners, kept_axes[:, None, :], axis=2).reshape(-1, 2)


def box_mesh(half_size) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of a box. MuJoCo would stretch a texture over its own boxes."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    sides = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = [[a, b, c] for a, b, c, _ in sides] + [[a, c, d] for a, _, c, d in sides]
    return corners * np.asarray(half_size), np.array(faces)
