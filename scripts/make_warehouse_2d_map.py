#!/usr/bin/env python3
"""Draw examples/maps/warehouse_2d, the clean warehouse map used by the 2D simulator.

Edit the obstacles below and run this script again to change the map.
"""

from pathlib import Path

import numpy as np

RESOLUTION = 0.05
MARGIN = 0.5  # unknown area around the building
WALL = 0.2
WIDTH, HEIGHT = 24.0, 16.0  # inside the walls, with the origin in the lower left corner

OCCUPIED, UNKNOWN, FREE = 0, 205, 254  # the grey values that map_saver_cli writes

# x_min, y_min, x_max, y_max in metres
OBSTACLES = [
    # Three rows of shelves with a wide aisle in the middle
    *[(x, y, x + 6.5, y + 1.0) for y in (3.5, 7.5, 11.5) for x in (4.0, 13.5)],
    # Different objects along the walls, so that the aisles do not all look the same
    (1.0, 14.0, 2.2, 15.2),
    (0.0, 5.5, 1.2, 6.0),
    (22.0, 1.0, 23.2, 1.8),
    (21.8, 12.5, 23.0, 13.5),
    (23.0, 7.0, 24.0, 9.0),
    (10.8, 9.9, 11.1, 10.2),
    (8.0, 15.4, 10.0, 16.0),
    (15.0, 0.0, 16.0, 0.5),
]

MAP_YAML = f"""\
image: warehouse_2d.pgm
mode: trinary
resolution: {RESOLUTION}
origin: [{-MARGIN}, {-MARGIN}, 0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.19
"""


def main() -> None:
    def cells(metres: float) -> int:
        return round((metres + MARGIN) / RESOLUTION)

    grid = np.full((cells(HEIGHT + MARGIN), cells(WIDTH + MARGIN)), UNKNOWN, dtype=np.uint8)

    def fill(x_min: float, y_min: float, x_max: float, y_max: float, value: int) -> None:
        grid[cells(y_min) : cells(y_max), cells(x_min) : cells(x_max)] = value

    fill(-WALL, -WALL, WIDTH + WALL, HEIGHT + WALL, OCCUPIED)
    fill(0.0, 0.0, WIDTH, HEIGHT, FREE)
    for obstacle in OBSTACLES:
        fill(*obstacle, OCCUPIED)

    maps = Path(__file__).resolve().parent.parent / "examples" / "maps"
    rows, cols = grid.shape
    # Image row 0 is the top of the map
    (maps / "warehouse_2d.pgm").write_bytes(f"P5\n{cols} {rows}\n255\n".encode() + np.flipud(grid).tobytes())
    (maps / "warehouse_2d.yaml").write_text(MAP_YAML, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
