import math

import numpy as np
import pytest

from isaacimi.shelf_docking import (
    LEGS,
    LEG_WIDTH,
    find_legs,
    find_shelf,
    in_front,
    inside_polygon,
    is_blocked,
    to_local,
    to_world,
    turned_like,
)

SENSOR = np.array([0.0, 0.0])


def scan(shelves, hidden=(), noise=0.005):
    """What a lidar in the origin sees of square legs, as points in the order of the beams."""
    corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * LEG_WIDTH / 2
    walls = []
    for number, shelf in enumerate(shelves):
        for leg in range(4):
            if (number, leg) not in hidden:
                square = to_world(shelf, LEGS[leg] + corners)
                walls += [(square[i], square[(i + 1) % 4]) for i in range(4)]
    walls = np.array(walls)
    start, along = walls[:, 0], walls[:, 1] - walls[:, 0]
    rng = np.random.default_rng(0)
    points = []
    for angle in np.linspace(-math.pi, math.pi, 1024, endpoint=False):
        ray = np.array([math.cos(angle), math.sin(angle)])
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ray[0] * along[:, 1] - ray[1] * along[:, 0]
            distance = (start[:, 0] * along[:, 1] - start[:, 1] * along[:, 0]) / cross
            position = (start[:, 0] * ray[1] - start[:, 1] * ray[0]) / cross
        hits = distance[(distance > 0) & (position >= 0) & (position <= 1)]
        if len(hits):
            points.append(ray * (hits.min() + rng.normal(0, noise)))
    return np.array(points).reshape(-1, 2)


def test_transforms_are_inverse():
    pose, points = (1.0, -2.0, 0.7), np.array([[0.3, 0.4], [-1, 2]])
    assert to_local(pose, to_world(pose, points)) == pytest.approx(points)
    assert to_world((1, 2, math.pi / 2), [[1, 0]]) == pytest.approx(np.array([[1, 3]]))


def test_legs_are_found_at_their_centres_and_walls_are_ignored():
    legs = find_legs(scan([(1.5, 0.2, 0.1)]), SENSOR)
    assert len(legs) == 4
    for leg in to_world((1.5, 0.2, 0.1), LEGS):
        assert np.linalg.norm(legs - leg, axis=1).min() < 0.015
    wall = np.stack([np.full(200, 2.0), np.linspace(-1, 1, 200)], axis=1)
    assert len(find_legs(wall, SENSOR)) == 0
    assert find_legs(np.empty((0, 2)), SENSOR).shape == (0, 2)


@pytest.mark.parametrize("shelf", [(1.5, 0.2, 0.1), (-1.4, -0.3, -0.2), (0.05, 0.02, 0.05)])
def test_shelf_is_found_although_it_is_not_where_it_should_be(shelf):
    expected = np.array(shelf) + [0.2, -0.15, 0.15]
    found = find_shelf(scan([shelf]), SENSOR, expected)
    assert found[:2] == pytest.approx(shelf[:2], abs=0.012)
    assert found[2] == pytest.approx(shelf[2], abs=0.02)


def test_three_legs_are_enough_but_two_are_not():
    shelf = (1.5, 0.2, 0.1)
    assert find_shelf(scan([shelf], hidden=[(0, 3)]), SENSOR, shelf) == pytest.approx(shelf, abs=0.02)
    assert find_shelf(scan([shelf], hidden=[(0, 3), (0, 1)]), SENSOR, shelf) is None
    assert find_shelf(np.empty((0, 2)), SENSOR, shelf) is None


def test_the_right_shelf_in_a_row_is_found():
    row = [(1.2 + 1.1 * i, 0.5, 0.0) for i in range(3)]
    for shelf in row[:2]:
        assert find_shelf(scan(row), SENSOR, np.add(shelf, (0.15, 0, 0))) == pytest.approx(shelf, abs=0.02)


def test_shelf_can_be_seen_from_both_sides():
    assert turned_like((1, 2, 0.1), 3.0) == pytest.approx((1, 2, 0.1 - math.pi))
    assert turned_like((1, 2, 0.1), -0.5) == pytest.approx((1, 2, 0.1))
    assert in_front((1, 2, math.pi / 2), 1.5) == pytest.approx((1, 0.5, math.pi / 2))


def test_only_things_in_the_direction_of_travel_block_the_way():
    size = (0.4, 0.25)
    ahead, beside, load = np.array([[0.6, 0.1]]), np.array([[0.6, 0.4]]), np.array([[0.38, 0.2]])
    assert is_blocked(ahead, size, (1, 0), 0.3)
    assert not is_blocked(ahead, size, (1, 0), 0.1)  # too far away to matter
    assert not is_blocked(ahead, size, (-1, 0), 0.3)
    assert not is_blocked(beside, size, (1, 0), 0.3)
    assert is_blocked(beside, size, (0.7, 0.7), 0.4)
    assert not is_blocked(load, size, (1, 0), 0.3)
    assert not is_blocked(ahead, size, (0, 0), 0.3)


@pytest.mark.parametrize("direction", [1, -1])
def test_inside_polygon(direction):
    corners = to_world((1.0, 2.0, 0.5), np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]]) * [0.4, 0.5])[::direction]
    points = to_world((1.0, 2.0, 0.5), [[0.0, 0.0], [0.39, 0.49], [0.41, 0.0], [0.0, -0.51]])
    assert inside_polygon(points, corners).tolist() == [True, True, False, False]
