#!/usr/bin/env python3
"""Draw examples/maps/warehouse_two_shelves_keepout, the area where a robot that carries a shelf must not drive.

The beams of the storage racks start at 1.18 m. A robot fits below them, but a shelf is 1.74 m high, and the lidar only
sees the posts. Edit the racks below and run this script again to change the map.
"""

from pathlib import Path

import numpy as np

RESOLUTION = 0.05
ORIGIN, SIZE = (-10.5, -9.2), (20.1, 27.4)  # of the building, in the coordinates of the blueprint

# x_min, y_min, x_max, y_max in metres
RACKS = [(-9.95, -3.8, -8.6, 12.5), (-0.9, -3.8, 0.4, 12.4)]

MAP_YAML = f"""\
image: warehouse_two_shelves_keepout.pgm
mode: trinary
resolution: {RESOLUTION}
origin: [{ORIGIN[0]}, {ORIGIN[1]}, 0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.19
"""


def main() -> None:
    grid = np.full((round(SIZE[1] / RESOLUTION), round(SIZE[0] / RESOLUTION)), 254, dtype=np.uint8)
    for rack in RACKS:
        x_min, y_min, x_max, y_max = (round((v - ORIGIN[i % 2]) / RESOLUTION) for i, v in enumerate(rack))
        grid[y_min:y_max, x_min:x_max] = 0

    maps = Path(__file__).resolve().parent.parent / "examples" / "maps"
    rows, cols = grid.shape
    # Image row 0 is the top of the map
    (maps / "warehouse_two_shelves_keepout.pgm").write_bytes(b"P5\n%d %d\n255\n" % (cols, rows) + grid[::-1].tobytes())
    (maps / "warehouse_two_shelves_keepout.yaml").write_text(MAP_YAML, newline="\n")


if __name__ == "__main__":
    main()
