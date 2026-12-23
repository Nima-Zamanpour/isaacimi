"""Mesh helpers: MuJoCo collides with the convex hull of a mesh, so concave ones are split into convex parts."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError

FLAT = 0.005  # metres, thinner parts are made this thick to give them a volume


def triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Split polygons, given as in USD, into (N, 3) triangles that share the first corner of their polygon."""
    counts, indices = np.asarray(counts), np.asarray(indices)
    starts = np.cumsum(counts) - counts
    per_face = np.maximum(counts - 2, 0)
    first = np.repeat(starts, per_face)
    offset = np.arange(per_face.sum()) - np.repeat(np.cumsum(per_face) - per_face, per_face)
    return np.stack([indices[first], indices[first + offset + 1], indices[first + offset + 2]], axis=-1)


def _group_points(points: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Number the grid cells that contain points: (index of one point per cell, cell number of every point)."""
    low = points.min(axis=0)
    cell = max(cell, float((points - low).max()) / 2**20)  # so that three coordinates fit into one integer
    x, y, z = np.round((points - low) / cell).astype(np.int64).T
    _, first, inverse = np.unique(x << 42 | y << 21 | z, return_index=True, return_inverse=True)
    return first, inverse


def weld(vertices: np.ndarray, faces: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge all vertices in the same grid cell and drop the triangles that collapse."""
    if len(faces) == 0:
        return vertices, faces
    first, inverse = _group_points(vertices, cell)
    faces = inverse[faces]
    a, b, c = faces.T
    return vertices[first], faces[(a != b) & (b != c) & (a != c)]


def simplify(vertices: np.ndarray, faces: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    """Weld vertices with a growing cell size until the mesh is small enough."""
    cell = 0.001
    while len(faces) > max_faces:
        vertices, faces = weld(vertices, faces, cell)
        cell *= 1.5
    return vertices, faces


def hull_volume(points: np.ndarray) -> float:
    """Volume of the convex hull, 0 for flat shapes."""
    try:
        return float(ConvexHull(points).volume)
    except (QhullError, ValueError):
        return 0.0


def _wasted_volume(triangles: np.ndarray) -> float:
    """Hull volume of a part, or that of its bounding box if it is too small for the difference to matter."""
    points = triangles.reshape(-1, 3)
    box = float(np.ptp(points, axis=0).prod())
    return box if box < 0.002 else hull_volume(points)


def convex_parts(vertices: np.ndarray, faces: np.ndarray, min_gain: float = 0.001, max_depth: int = 8) -> list:
    """Cover a mesh with convex parts, returned as point sets.

    A part is split further only while this removes a worthwhile amount of empty space (in cubic metres).
    """
    vertices, faces = weld(vertices, faces, 0.002)
    vertices, faces = simplify(vertices, faces, 20000)
    if len(faces) == 0:
        return []
    return _without_enclosed([_hull_points(part) for part in _split(vertices[faces], min_gain, max_depth)])


def cached_convex_parts(vertices: np.ndarray, faces: np.ndarray, max_depth: int = 8) -> list:
    """Like ``convex_parts``, but remember the result on disk, because big meshes take several seconds."""
    # This file is part of the key, so that changes to it have an effect
    key = hashlib.sha256(Path(__file__).read_bytes())
    for array in (vertices, faces, np.array(max_depth)):
        key.update(np.ascontiguousarray(array).tobytes())
    folder = Path(os.environ.get("ISAACIMI_CACHE") or Path.home() / ".cache" / "isaacimi")
    path = folder / f"{key.hexdigest()[:32]}.npz"
    try:
        with np.load(path) as saved:
            return [saved[f"arr_{i}"] for i in range(len(saved.files))]
    except (OSError, ValueError, KeyError, BadZipFile):
        parts = convex_parts(vertices, faces, max_depth=max_depth)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(f".{os.getpid()}.tmp")
        with open(unfinished, "wb") as file:
            np.savez(file, *parts)
        os.replace(unfinished, path)
    except OSError:
        pass  # a cache that cannot be written only costs time
    return parts


def _without_enclosed(parts: list, tolerance: float = 0.003) -> list:
    """Drop parts that lie inside a bigger one, such as screws in a board."""
    kept, hulls = [], []
    for part in sorted(parts, key=hull_volume, reverse=True):
        if not any((part @ planes[:, :3].T + planes[:, 3] < tolerance).all() for planes in hulls):
            kept.append(part)
            hulls.append(ConvexHull(part).equations)
    return kept


def _split(triangles: np.ndarray, min_gain: float, depth: int) -> list:
    volume = _wasted_volume(triangles)
    needed = max(min_gain, 0.1 * volume)
    if depth == 0 or volume <= needed:
        return [triangles]

    # Count pieces that a cut separates from each other on their own. Otherwise, cutting below a table top would
    # look useless, because the hull around all four legs is as big as the space between them.
    best_gain, best = needed, None
    candidates = [(None, None)] + [(axis, at) for axis in range(3) for at in _cut_positions(triangles[..., axis])]
    for axis, position in candidates:
        sides = [triangles] if axis is None else [_clip(triangles, axis, position, sign) for sign in (1.0, -1.0)]
        parts = [part for side in sides if len(side) for part in _pieces(side, min_gain)]
        gain = volume - sum(_wasted_volume(part) for part in parts)
        if gain > best_gain:
            best_gain, best = gain, parts
    if best is None and volume > 0.05:
        best = _slice(triangles, volume - needed, min_gain)
    if best is None:
        return [triangles]
    return [q for part in best for q in _split(part, min_gain, depth - 1)]


def _slice(triangles: np.ndarray, max_volume: float, min_gain: float) -> list | None:
    """Cut into several slices at once, or return None if they are not below the given volume.

    In a shelf, a single cut never helps, because the posts still connect one board to the next. With a cut above and
    one below, the posts in between are on their own.
    """
    best = None
    for axis in range(3):
        cuts = _cut_positions(triangles[..., axis], 10)
        slices, rest = [], triangles
        for position in cuts:
            slices.append(_clip(rest, axis, position, -1.0))
            rest = _clip(rest, axis, position, 1.0)
        slices.append(rest)

        # Find the pieces of each slice, and which pieces of neighbouring slices touch. Then every way to merge
        # slices can be judged from these few pieces instead of from all the triangles.
        everything = np.concatenate(slices)
        slice_of = np.repeat(np.arange(len(slices)), [len(part) for part in slices])
        points = _group_points(everything.reshape(-1, 3), 1e-5)[1].reshape(-1, 3)
        piece = _connected(points + slice_of[:, None] * (points.max() + 1))
        _, first = np.unique(piece, return_index=True)
        piece_slice = slice_of[first]
        order = np.argsort(piece, kind="stable")
        starts = np.searchsorted(piece[order], np.arange(len(first)))
        low = np.minimum.reduceat(everything.min(axis=1)[order], starts)
        high = np.maximum.reduceat(everything.max(axis=1)[order], starts)
        pairs = np.unique(np.stack([points.ravel(), np.repeat(piece, 3)], axis=1), axis=0)
        shared = pairs[1:, 0] == pairs[:-1, 0]
        touching = np.unique(np.stack([pairs[:-1, 1][shared], pairs[1:, 1][shared]], axis=1), axis=0)

        def box_volume(start: int, end: int) -> float:
            chosen = np.flatnonzero((piece_slice >= start) & (piece_slice < end))
            if len(chosen) == 0:
                return 0.0
            links = np.searchsorted(chosen, touching[np.isin(touching, chosen).all(axis=1)])
            graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(len(chosen), len(chosen)))
            labels = connected_components(graph, directed=False)[1]
            order = np.argsort(labels, kind="stable")
            starts = np.searchsorted(labels[order], np.arange(labels.max() + 1))
            size = np.maximum.reduceat(high[chosen][order], starts) - np.minimum.reduceat(low[chosen][order], starts)
            return float(size.prod(axis=1).sum())

        # The cheapest way to merge the first n slices: (volume, borders). The extra cost prefers fewer slices.
        cheapest = [(0.0, [0])]
        for end in range(1, len(slices) + 1):
            cheapest.append(
                min((cheapest[i][0] + box_volume(i, end) + 1e-4, cheapest[i][1] + [end]) for i in range(end))
            )
        volume, borders = cheapest[-1]
        if volume < max_volume:
            max_volume = volume
            merged = [np.concatenate(slices[i:j]) for i, j in zip(borders, borders[1:])]
            best = [part for group in merged if len(group) for part in _pieces(group, min_gain)]
    return best


def _connected(corners: np.ndarray) -> np.ndarray:
    """Number the groups of triangles that share corners, given the (N, 3) numbers of their corners."""
    _, ids = np.unique(corners, return_inverse=True)
    ids = ids.reshape(-1, 3)
    size = ids.max() + 1
    rows, columns = np.r_[ids[:, 0], ids[:, 0]], np.r_[ids[:, 1], ids[:, 2]]
    graph = coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(size, size))
    return connected_components(graph, directed=False)[1][ids[:, 0]]


def _pieces(triangles: np.ndarray, min_gain: float) -> list:
    """The separate pieces of a mesh, or all of it if there is hardly any space between them."""
    pieces = _components(triangles)
    if len(pieces) > 1 and _wasted_volume(triangles) - sum(map(_wasted_volume, pieces)) < min_gain:
        return [triangles]
    return pieces


def _components(triangles: np.ndarray) -> list:
    """Split into groups of triangles that touch each other."""
    labels = _connected(_group_points(triangles.reshape(-1, 3), 1e-5)[1].reshape(-1, 3))
    count = labels.max() + 1
    order = np.argsort(labels, kind="stable")
    return np.split(triangles[order], np.cumsum(np.bincount(labels, minlength=count))[:-1])


def _cut_positions(coordinates: np.ndarray, count: int = 12) -> np.ndarray:
    """Candidate cuts along one axis: evenly spaced ones and, if there are few, the corners of the shape."""
    low, high = coordinates.min(), coordinates.max()
    if high - low < 4 * FLAT:
        return np.empty(0)
    corners = np.unique(np.round(coordinates, 3))
    if len(corners) > count:
        corners = corners[np.linspace(0, len(corners) - 1, count).astype(int)]
    positions = np.unique(np.r_[np.linspace(low, high, 8), corners])
    return positions[(positions > low + FLAT) & (positions < high - FLAT)]


def _clip(triangles: np.ndarray, axis: int, position: float, sign: float) -> np.ndarray:
    """The part of the triangles on one side of an axis-aligned plane."""
    height = sign * (triangles[..., axis] - position)
    inside = height >= 0
    count = inside.sum(axis=1)
    kept = [triangles[count == 3]]
    for number in (1, 2):
        mask = count == number
        if not mask.any():
            continue
        # Rotate the corners so that the one alone on its side of the plane comes first
        alone = (inside[mask] if number == 1 else ~inside[mask]).argmax(axis=1)
        order = (alone[:, None] + np.arange(3)) % 3
        rows = np.arange(len(order))[:, None]
        (a, b, c), h = np.moveaxis(triangles[mask][rows, order], 1, 0), height[mask][rows, order]
        ab = a + (h[:, 0] / (h[:, 0] - h[:, 1]))[:, None] * (b - a)
        ac = a + (h[:, 0] / (h[:, 0] - h[:, 2]))[:, None] * (c - a)
        if number == 1:
            kept.append(np.stack([a, ab, ac], axis=1))
        else:
            kept += [np.stack([ab, b, c], axis=1), np.stack([ab, c, ac], axis=1)]
    return np.concatenate(kept)


def _hull_points(triangles: np.ndarray) -> np.ndarray:
    """Corners of the convex hull. Flat shapes get a small thickness."""
    points = np.unique(triangles.reshape(-1, 3), axis=0)
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False) if len(points) > 3 else (0, 0, _frame(centred))
    thickness = np.ptp(centred @ axes.T, axis=0)
    for axis, size in zip(axes, thickness):
        if size < FLAT:
            points = np.concatenate([points - axis * FLAT / 2, points + axis * FLAT / 2])
    return points[ConvexHull(points).vertices]


def _frame(centred: np.ndarray) -> np.ndarray:
    """Orthonormal axes for a single triangle, the last one being its normal."""
    first = centred[1] - centred[0]
    first = first / np.linalg.norm(first)
    normal = np.cross(first, centred[2] - centred[0])
    length = np.linalg.norm(normal)
    if length < 1e-12:
        normal = np.cross(first, np.eye(3)[np.abs(first).argmin()])
        length = np.linalg.norm(normal)
    normal = normal / length
    return np.stack([first, np.cross(normal, first), normal])
