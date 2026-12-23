import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from isaacimi.cli import cli_main
from isaacimi.sim2d import (
    NOISE_PRESETS,
    GridWorld,
    Lidar,
    OdometryNoise,
    OmniOdometry,
    Recording,
    Scenario,
    ScenarioError,
    Simulator2D,
    WheelOdometry,
    load_scenario,
    run_scenario,
)
from isaacimi.sim2d.lidar import cast_rays
from isaacimi.sim2d.motion import compose, move
from isaacimi.sim2d.world import read_pgm

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
WAREHOUSE_LOOP = EXAMPLES / "sim2d" / "warehouse_loop.yaml"


def make_world(occupied, resolution=0.1, origin=(0.0, 0.0)):
    occupied = np.asarray(occupied, dtype=bool)
    return GridWorld(occupied=occupied, free=~occupied, resolution=resolution, origin=origin)


@pytest.fixture
def room():
    """A 10 x 6 m room whose walls are one 0.1 m cell thick, with the lower left corner at (-1, -2)."""
    occupied = np.zeros((60, 100), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    return make_world(occupied, origin=(-1.0, -2.0))


@pytest.fixture
def quiet_lidar():
    return Lidar(num_beams=36, range_std=0.0)


class TestWorld:
    def test_map_orientation_and_cell_types(self, tmp_path):
        # The top image row is the highest y
        (tmp_path / "map.pgm").write_bytes(b"P5\n# a comment\n3 2\n255\n" + bytes([0, 254, 254, 254, 254, 205]))
        info = dict(image="map.pgm", resolution=0.5, origin=[1, 2, 0], negate=0, occupied_thresh=0.65, free_thresh=0.19)
        (tmp_path / "map.yaml").write_text(yaml.safe_dump(info))
        world = GridWorld.from_map_yaml(tmp_path / "map.yaml")
        assert world.occupied.tolist() == [[False, False, False], [True, False, False]]
        assert world.free.tolist() == [[True, True, False], [False, True, True]]  # 205 is unknown
        assert world.extent == (1.0, 2.5, 2.0, 3.0)

    @pytest.mark.parametrize("data", [b"", b"P2\n1 1\n255\n0", b"P5\n4 4\n255\n\x00", b"P5\n# only a comment"])
    def test_bad_pgm_is_rejected(self, tmp_path, data):
        (tmp_path / "bad.pgm").write_bytes(data)
        with pytest.raises(ValueError):
            read_pgm(tmp_path / "bad.pgm")

    @pytest.mark.parametrize("name", ["demo_map", "warehouse_2d"])
    def test_shipped_maps_load(self, name):
        world = GridWorld.from_map_yaml(EXAMPLES / "maps" / f"{name}.yaml")
        assert world.occupied.any() and world.free.any()

    def test_is_blocked_measures_to_the_edge_of_a_cell(self, room):
        # The inner face of the left wall is at x = -0.9
        assert not room.is_blocked(-0.59, 1.0, 0.3)
        assert room.is_blocked(-0.61, 1.0, 0.3)

    def test_outside_and_unknown_are_blocked(self):
        world = GridWorld(np.zeros((10, 10), bool), np.zeros((10, 10), bool), 0.1)
        assert world.is_blocked(0.5, 0.5, 0.1)
        world = make_world(np.zeros((10, 10)))
        assert not world.is_blocked(0.5, 0.5, 0.1)
        assert world.is_blocked(0.05, 0.5, 0.1)
        assert world.is_blocked(5.0, 0.5, 0.1)


class TestLidar:
    def test_distances_to_the_walls(self, room):
        angles = np.array([0.0, math.pi / 2, math.pi, -math.pi / 2, math.pi / 4])
        ranges = cast_rays(room, 2.0, 1.0, angles, 20.0)
        # Inner faces at x = -0.9 and 8.9, y = -1.9 and 3.9
        assert ranges == pytest.approx([6.9, 2.9, 2.9, 2.9, 2.9 * math.sqrt(2)])

    def test_matches_stepping_along_the_ray(self):
        """Compare with a slow, simple method on random clutter."""
        rng = np.random.default_rng(1)
        world = make_world(rng.random((40, 50)) < 0.05)
        x, y = 2.52, 1.97
        world.occupied[19, 25] = False
        angles = rng.uniform(-math.pi, math.pi, 100)
        ranges = cast_rays(world, x, y, angles, 3.0)

        step = 0.0005
        for angle, measured in zip(angles, ranges):
            t = np.arange(0.0, 3.0, step)
            cols = np.floor((x + t * math.cos(angle)) / 0.1).astype(int)
            rows = np.floor((y + t * math.sin(angle)) / 0.1).astype(int)
            inside = (rows >= 0) & (rows < 40) & (cols >= 0) & (cols < 50)
            hit = np.zeros(len(t), dtype=bool)
            hit[inside] = world.occupied[rows[inside], cols[inside]]
            if math.isinf(measured):
                assert hit.sum() <= 2  # stepping may still clip a corner
            else:
                # The ray is free before the measured distance and occupied right after it
                assert hit[t < measured - step].sum() <= 2
                k = int(measured / step) + 1
                assert hit[k : k + 2].any() or k >= len(t) - 1

    def test_nothing_in_range_is_inf(self, room, quiet_lidar):
        lidar = dataclasses.replace(quiet_lidar, max_range=1.0)
        assert np.isinf(lidar.scan(room, np.array([4.0, 1.0, 0.0]), np.random.default_rng(0))).all()

    def test_beams_turn_with_the_robot(self, room, quiet_lidar):
        rng = np.random.default_rng(0)
        scan = quiet_lidar.scan(room, np.array([2.0, 1.0, 0.0]), rng)
        turned = quiet_lidar.scan(room, np.array([2.0, 1.0, math.radians(30)]), rng)
        assert turned == pytest.approx(np.roll(scan, -3))  # 10 degrees per beam

    def test_noise_and_dropout(self, room):
        lidar = Lidar(num_beams=5000, max_range=20.0, range_std=0.05, dropout=0.2)
        pose = np.array([2.0, 1.0, 0.0])
        scan = lidar.scan(room, pose, np.random.default_rng(0))
        errors = scan - cast_rays(room, 2.0, 1.0, lidar.angles, 20.0)
        hit = np.isfinite(scan)
        assert 1 - hit.mean() == pytest.approx(0.2, abs=0.03)
        assert errors[hit].std() == pytest.approx(0.05, rel=0.1)


class TestMotion:
    def test_quarter_circle(self):
        pose = move(np.array([1.0, 2.0, 0.0]), math.pi / 2, math.pi / 2)  # radius 1
        assert pose == pytest.approx([2.0, 3.0, math.pi / 2])

    def test_compose_with_many_poses(self):
        poses = compose([1.0, 0.0, math.pi / 2], np.array([[1.0, 0.0, 0.0], [0.0, 1.0, math.pi]]))
        assert poses == pytest.approx(np.array([[1.0, 1.0, math.pi / 2], [0.0, 0.0, -math.pi / 2]]))

    def test_odometry_without_noise_is_exact(self):
        odometry, pose = WheelOdometry(OdometryNoise(), np.random.default_rng(0)), np.zeros(3)
        for _ in range(100):
            pose = move(pose, 0.05, 0.02)
            odometry.update(0.05, 0.02)
        assert odometry.pose == pytest.approx(pose)

    def test_systematic_errors(self):
        noise = OdometryNoise(distance_scale=1.1, heading_bias=0.05)
        odometry = WheelOdometry(noise, np.random.default_rng(0))
        odometry.update(2.0, 0.0)
        assert odometry.pose == pytest.approx(move(np.zeros(3), 2.2, 0.1))

    @pytest.mark.parametrize("steps", [1, 25])
    def test_random_drift_does_not_depend_on_the_time_step(self, steps):
        noise = OdometryNoise(distance_std=0.02, heading_std=0.01)
        rng = np.random.default_rng(0)
        ends = []
        for _ in range(1500):
            odometry = WheelOdometry(noise, rng)
            for _ in range(steps):
                odometry.update(4.0 / steps, 0.0)
            ends.append(odometry.pose)
        x_std, _, yaw_std = np.std(ends, axis=0)
        assert x_std == pytest.approx(0.04, rel=0.1)
        assert yaw_std == pytest.approx(0.02, rel=0.1)


    def test_sideways_odometry(self):
        exact = OmniOdometry(OdometryNoise(), np.random.default_rng(0), pose=(1.0, 2.0, math.pi / 2))
        assert exact.update([0.5, 0.2, 0.1]) == pytest.approx([0.5, 0.2, 0.1])
        assert exact.pose == pytest.approx([0.8, 2.5, math.pi / 2 + 0.1])

        noise = OdometryNoise(distance_scale=1.1, heading_bias=0.05)
        drifting = OmniOdometry(noise, np.random.default_rng(0))
        drifting.update([0.0, 2.0, 0.0])
        assert drifting.pose == pytest.approx([0.0, 2.2, 0.1])

    def test_standing_still_causes_no_drift(self):
        odometry = OmniOdometry(NOISE_PRESETS["high"], np.random.default_rng(0))
        for _ in range(100):
            odometry.update([0.0, 0.0, 0.0])
        assert odometry.pose == pytest.approx([0.0, 0.0, 0.0])


class TestSimulator:
    def test_stops_in_front_of_a_wall(self, room):
        sim = Simulator2D(room, (2.0, 1.0, 0.0), robot_radius=0.3)
        sim.step(1.0, 0.0, 1.0)
        assert not sim.collided
        sim.step(100.0, 0.0, 1.0)  # fast enough to jump over the wall in a single step
        assert sim.collided
        assert 8.45 < sim.pose[0] <= 8.6 + 1e-9
        assert sim.odom_pose[0] == pytest.approx(sim.pose[0] - 2.0)
        assert sim.time == pytest.approx(2.0)

    def test_start_inside_a_wall_is_rejected(self, room):
        with pytest.raises(ValueError, match="does not fit"):
            Simulator2D(room, (-0.95, 1.0, 0.0))

    def test_odometry_noise_does_not_change_the_lidar(self, room):
        scans = []
        for noise in (NOISE_PRESETS["none"], NOISE_PRESETS["high"]):
            sim = Simulator2D(room, (2.0, 1.0, 0.0), noise=noise, seed=3)
            sim.step(1.0, 0.1, 0.5)
            scans.append(sim.scan())
        assert np.array_equal(*scans)


class TestScenario:
    @pytest.fixture
    def scenario(self, room, quiet_lidar):
        return Scenario(world=room, start=(1.0, 0.0, 0.0), waypoints=[(4.0, 0.0), (4.0, 2.0)], lidar=quiet_lidar)

    def test_reaches_the_waypoints_and_records_scans(self, scenario):
        recording = run_scenario(scenario)
        for waypoint in scenario.waypoints:
            assert np.linalg.norm(recording.true_poses[:, :2] - waypoint, axis=1).min() < 0.35
        n = len(recording.times)
        assert recording.true_poses.shape == recording.odom_poses.shape == (n, 3)
        assert recording.scans.shape == (n, 36)
        assert np.diff(recording.times) == pytest.approx(0.1)

    def test_same_seed_gives_the_same_run(self, scenario):
        first, second = run_scenario(scenario), run_scenario(scenario)
        other = run_scenario(dataclasses.replace(scenario, seed=1))
        assert np.array_equal(first.odom_poses, second.odom_poses)
        assert np.array_equal(first.true_poses, other.true_poses)
        assert not np.array_equal(first.odom_poses, other.odom_poses)

    def test_without_noise_odometry_and_map_are_right(self, scenario):
        recording = run_scenario(dataclasses.replace(scenario, odometry_noise="none"))
        assert recording.aligned_odom_poses == pytest.approx(recording.true_poses)
        assert recording.position_errors(recording.aligned_odom_poses).max() < 1e-9
        points = recording.scan_points(recording.true_poses)
        x, y = points.T
        distance_to_wall = np.min(np.abs([x + 0.9, x - 8.9, y + 1.9, y - 3.9]), axis=0)
        assert distance_to_wall.max() < 1e-5

    def test_save_and_load(self, scenario, tmp_path):
        recording = run_scenario(scenario)
        recording.save(tmp_path / "run.npz")
        loaded = Recording.load(tmp_path / "run.npz")
        for field in dataclasses.fields(Recording):
            assert np.array_equal(getattr(loaded, field.name), getattr(recording, field.name))

    def test_blocked_route(self, scenario):
        with pytest.raises(ScenarioError, match="hit an obstacle"):
            run_scenario(dataclasses.replace(scenario, waypoints=[(20.0, 0.0)]))

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"waypoints": []}, "waypoints"),
            ({"odometry_noise": "extreme"}, "odometry_noise"),
            ({"lidar": {"beams": 3}}, "beams"),
            ({"start": [0, 0]}, "start"),
        ],
    )
    def test_invalid_scenario_file(self, tmp_path, change, message):
        data = {"map": "map.yaml", "start": [0, 0, 0], "waypoints": [[1, 0]], **change}
        path = tmp_path / "scenario.yaml"
        path.write_text(yaml.safe_dump(data))
        with pytest.raises(ScenarioError, match=message):
            load_scenario(path)


class TestWarehouseLoop:
    def test_route_is_drivable_and_closes_the_loop(self):
        scenario = load_scenario(WAREHOUSE_LOOP)
        assert scenario.odometry_noise == "medium"
        scenario = dataclasses.replace(scenario, lidar=Lidar(num_beams=4), scan_period=0.5)
        true_poses = run_scenario(scenario).true_poses
        from_start = np.linalg.norm(true_poses[:, :2] - scenario.start[:2], axis=1)
        assert from_start.max() > 15
        assert from_start[len(from_start) // 2 :].min() < 0.75

    def test_command_line(self, tmp_path):
        data = yaml.safe_load(WAREHOUSE_LOOP.read_text(encoding="utf-8"))
        data.update(map=str(EXAMPLES / "maps" / "warehouse_2d.yaml"), waypoints=[[4, 2]])
        scenario, output, plot = tmp_path / "short.yaml", tmp_path / "run.npz", tmp_path / "run.png"
        scenario.write_text(yaml.safe_dump(data))
        args = ["sim2d", "run", str(scenario), "-o", str(output), "--plot", str(plot), "--noise", "none", "--seed", "4"]
        result = CliRunner().invoke(cli_main, args)
        assert result.exit_code == 0, result.output
        assert "Odometry error: 0.00 m" in result.output
        assert Recording.load(output).distance_travelled == pytest.approx(1.8, abs=0.1)
        assert plot.read_bytes().startswith(b"\x89PNG")

    def test_command_line_reports_a_bad_scenario(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text("map: 3")
        result = CliRunner().invoke(cli_main, ["sim2d", "run", str(path)])
        assert result.exit_code == 1
        assert "Invalid scenario" in result.output
