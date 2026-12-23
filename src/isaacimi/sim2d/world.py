"""Occupancy grid worlds, loaded from the same map files that the Nav2 map server uses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


def read_pgm(path: str | Path) -> np.ndarray:
    """Read a binary (P5) 8-bit PGM image into an array of shape (height, width)."""
    data = Path(path).read_bytes()
    fields: list[bytes] = []
    pos = 0
    while len(fields) < 4:
        while pos < len(data) and data[pos : pos + 1].isspace():
            pos += 1
        if data[pos : pos + 1] == b"#":  # comments run to the end of the line
            pos = data.find(b"\n", pos)
            if pos < 0:
                break
            continue
        start = pos
        while pos < len(data) and not data[pos : pos + 1].isspace():
            pos += 1
        if start == pos:
            break
        fields.append(data[start:pos])
    if len(fields) < 4 or fields[0] != b"P5" or int(fields[3]) != 255:
        raise ValueError(f"Not a binary 8-bit PGM image: {path}")

    width, height = int(fields[1]), int(fields[2])
    pixels = np.frombuffer(data, dtype=np.uint8, offset=pos + 1)  # one whitespace byte ends the header
    if pixels.size < width * height:
        raise ValueError(f"PGM image is truncated: {path}")
    return pixels[: width * height].reshape(height, width)


@dataclass(frozen=True)
class GridWorld:
    """A 2D world made of square cells.

    Cell ``[row, col]`` covers x from ``origin[0] + col * resolution`` and y from ``origin[1] + row * resolution``,
    so row 0 is the bottom of the map. Cells that are neither occupied nor free are unknown.
    """

    occupied: np.ndarray
    free: np.ndarray
    resolution: float
    origin: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_map_yaml(cls, path: str | Path) -> GridWorld:
        """Load a map saved by ``map_saver_cli`` (YAML file plus PGM image)."""
        path = Path(path)
        info = yaml.safe_load(path.read_text(encoding="utf-8"))
        origin = info["origin"]
        if abs(origin[2]) > 1e-9:
            raise ValueError(f"Maps with a rotated origin are not supported: {path}")

        pixels = read_pgm(path.parent / info["image"]).astype(float)
        darkness = pixels / 255.0 if info.get("negate", 0) else 1.0 - pixels / 255.0
        darkness = np.flipud(darkness)  # image row 0 is the top of the map
        return cls(
            occupied=darkness > info["occupied_thresh"],
            free=darkness < info["free_thresh"],
            resolution=float(info["resolution"]),
            origin=(float(origin[0]), float(origin[1])),
        )

    def save_map(self, path: str | Path) -> None:
        """Save as a YAML file plus PGM image that the Nav2 map server can load."""
        path = Path(path).with_suffix(".yaml")
        pixels = np.full(self.occupied.shape, 205, dtype=np.uint8)  # the grey values that map_saver_cli writes
        pixels[self.free] = 254
        pixels[self.occupied] = 0
        rows, cols = pixels.shape
        image = path.with_suffix(".pgm")
        image.write_bytes(f"P5\n{cols} {rows}\n255\n".encode() + np.flipud(pixels).tobytes())
        info = {
            "image": image.name,
            "mode": "trinary",
            "resolution": self.resolution,
            "origin": [*map(float, self.origin), 0.0],
            "negate": 0,
            "occupied_thresh": 0.65,
            "free_thresh": 0.19,  # just below the value of unknown cells, which must not count as free
        }
        path.write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Map bounds as (x_min, x_max, y_min, y_max)."""
        rows, cols = self.occupied.shape
        x, y = self.origin
        return x, x + cols * self.resolution, y, y + rows * self.resolution

    def is_blocked(self, x: float, y: float, radius: float) -> bool:
        """Whether a disc touches anything that is not known to be free, including the area outside the map."""
        x_min, x_max, y_min, y_max = self.extent
        if x - radius < x_min or x + radius > x_max or y - radius < y_min or y + radius > y_max:
            return True

        # Disc centre and radius in cells
        u, v, r = (x - x_min) / self.resolution, (y - y_min) / self.resolution, radius / self.resolution
        row0, col0 = int(v - r), int(u - r)
        window = self.free[row0 : int(v + r) + 1, col0 : int(u + r) + 1]
        rows, cols = np.nonzero(~window)
        # Distance from the disc centre to the nearest point of each blocked cell
        du = u - np.clip(u, cols + col0, cols + col0 + 1)
        dv = v - np.clip(v, rows + row0, rows + row0 + 1)
        return bool(np.any(du * du + dv * dv < r * r))
