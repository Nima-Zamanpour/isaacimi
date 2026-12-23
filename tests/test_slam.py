import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from isaacimi.cli import cli_main
from isaacimi.sim2d import GridWorld, Lidar, Scenario, load_scenario, run_scenario
from isaacimi.sim2d.motion import compose, relative
from isaacimi.slam import PoseGraph, ScanMatcher, Slam, SlamConfig, build_map, run_slam
from isaacimi.slam.scan_matching import LikelihoodField, ScanPoints, transform

WAREHOUSE_LOOP = Path(__file__).resolve().parent.parent / "examples" / "sim2d" / "warehouse_loop.yaml"


@pytest.fixture(scope="module")
def warehouse_run():
    """The example drive with fewer beams and scans, to keep the tests fast."""
    scenario = load_scenario(WAREHOUSE_LOOP)
    return run_scenario(dataclasses.replace(scenario, lidar=Lidar(num_beams=180, dropout=0.01), scan_period=0.3))


@pytest.fixture(scope="module")
def warehouse_slam(warehouse_run):
    return run_slam(warehouse_run)


@pytest.fixture(scope="module")
def room_scenario():
    """A short drive in an L-shaped room."""
    occupied = np.zeros((120, 160), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    occupied[70:, 90:] = True
    world = GridWorld(occupied, ~occupied, 0.05)
    return Scenario(world, (1.0, 1.0, 0.0), [(6.0, 1.5), (3.0, 2.0), (2.5, 4.5)], Lidar(num_beams=180), scan_period=0.2)


def rms_error(recording, poses):
    return float(np.sqrt((recording.position_errors(poses) ** 2).mean()))


def test_relative_undoes_compose():
    a, b = np.array([1.0, -2.0, 2.5]), np.array([[0.5, 3.0, 1.5], [-1.0, 0.0, -3.0]])
    assert relative(a, compose(a, b)) == pytest.approx(b)


class TestScanMatching:
    def test_field_follows_the_distance_to_the_nearest_point(self):
        field = LikelihoodField(np.array([[0.0, 0.0], [1.0, 0.0]]), sigma=0.1)
        # Cell centres, where the interpolation is exact
        centres = field.origin + (np.array([[8, 8], [10, 9], [6, 11], [27, 8]]) + 0.5) * field.resolution
        distance = np.minimum(np.linalg.norm(centres, axis=1), np.linalg.norm(centres - [1.0, 0.0], axis=1))
        value, _ = field.interpolate(centres)
        assert distance.max() < 0.3
        assert value == pytest.approx(np.exp(-0.5 * (distance / 0.1) ** 2))
        assert field.interpolate(np.array([[50.0, 50.0]]))[0] == 0

    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        field = LikelihoodField(rng.uniform(0, 1, (20, 2)), sigma=0.1)
        points, h = rng.uniform(0.1, 0.9, (50, 2)), 1e-7
        gradient = field.interpolate(points)[1]
        for axis in range(2):
            shift = np.eye(2)[axis] * h
            difference = (field.interpolate(points + shift)[0] - field.interpolate(points - shift)[0]) / (2 * h)
            assert gradient[:, axis] == pytest.approx(difference, abs=1e-4)

    def test_wall_directions(self):
        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        with np.errstate(divide="ignore"):
            scan = np.where(np.abs(angles) < 1.0, 2.0 / np.cos(angles), np.inf)  # a wall at x = 2
        points = ScanPoints.from_scan(scan, angles)
        assert len(points) == np.isfinite(scan).sum()
        assert points.points[:, 0] == pytest.approx(2.0)
        assert points.projections[50] == pytest.approx(np.diag([1.0, 0.0]), abs=1e-9)

    @pytest.mark.parametrize("range_std, tolerance", [(0.01, 0.01), (0.0, 0.03)])
    def test_corrects_a_wrong_guess(self, room_scenario, range_std, tolerance):
        """Without any noise, all hits on a wall share one row of cells, and the field is flat across half a cell."""
        world, lidar = room_scenario.world, dataclasses.replace(room_scenario.lidar, range_std=range_std)
        rng = np.random.default_rng(0)
        first, second = np.array([2.0, 2.0, 0.0]), np.array([2.2, 2.1, 0.1])
        reference, scan = (ScanPoints.from_scan(lidar.scan(world, p, rng), lidar.angles) for p in (first, second))
        matcher = ScanMatcher(transform(first, reference.outline))
        match = matcher.refine(scan, second + [0.1, -0.08, 0.05])
        assert match.pose == pytest.approx(second, abs=tolerance)
        assert match.score > 0.7
        match = matcher.search(scan, second + [1.0, -0.8, 0.25], distance=1.5, angle=0.35)
        assert match.pose == pytest.approx(second, abs=tolerance)

    def test_new_wall_is_not_pulled_back_to_the_mapped_part(self):
        """In a corridor, the walls seen for the first time must not shorten the motion."""
        wall = np.arange(-4.0, 4.0, 0.05)
        reference = np.concatenate([np.column_stack([wall, np.full_like(wall, y)]) for y in (-1.0, 1.0)])
        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        with np.errstate(divide="ignore"):
            scan = 1.0 / np.abs(np.sin(angles))
        scan[scan > 4.0] = np.inf
        moved = np.array([1.0, 0.0, 0.0])
        match = ScanMatcher(reference).refine(ScanPoints.from_scan(scan, angles), moved, prior_std=(0.05, 0.03))
        assert match.pose == pytest.approx(moved, abs=0.01)


class TestPoseGraph:
    @pytest.fixture
    def square(self):
        """True poses around a square, and odometry with a heading error that leaves the loop open."""
        step, corner = np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, math.pi / 2])
        motions = [corner if k % 5 == 4 else step for k in range(20)]
        true, drifted = [np.zeros(3)], [np.zeros(3)]
        graph = PoseGraph()
        for k, motion in enumerate(motions):
            measured = motion + [0.0, 0.0, 0.02]
            true.append(compose(true[-1], motion))
            drifted.append(compose(drifted[-1], measured))
            graph.add_edge(k, k + 1, measured, (0.05, 0.02))
        return graph, np.array(true), np.array(drifted)

    def test_without_loop_closure_nothing_changes(self, square):
        graph, _, drifted = square
        assert graph.optimize(drifted) == pytest.approx(drifted)

    def test_loop_closure_removes_the_drift(self, square):
        graph, true, drifted = square
        graph.add_edge(0, 20, relative(true[0], true[20]), (0.01, 0.01), robust=True)
        before = np.linalg.norm(drifted[:, :2] - true[:, :2], axis=1)
        after = np.linalg.norm(graph.optimize(drifted)[:, :2] - true[:, :2], axis=1)
        assert before[-1] > 1.0
        assert after[-1] < 0.05
        assert after.max() < before.max() / 2

    def test_wrong_loop_closure_has_little_effect(self, square):
        graph, true, _ = square
        for k in (18, 19, 20):
            graph.add_edge(k - 18, k, relative(true[k - 18], true[k]), (0.01, 0.01), robust=True)
        good = graph.optimize(true)
        graph.add_edge(2, 12, np.zeros(3), (0.01, 0.01), robust=True)  # claims two opposite sides are one place
        assert np.linalg.norm((graph.optimize(good) - good)[:, :2], axis=1).max() < 0.1


class TestMapping:
    def test_map_matches_the_world(self, room_scenario):
        recording = run_scenario(room_scenario)
        world, grid = room_scenario.world, build_map(recording.true_poses, recording.scans, recording.angles)
        rows, cols = np.nonzero(grid.occupied)
        x, y = grid.origin[0] + (cols + 0.5) * 0.05, grid.origin[1] + (rows + 0.5) * 0.05
        padded = np.pad(world.occupied, 2)
        near_wall = np.zeros_like(padded)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                near_wall |= np.roll(padded, (dr, dc), axis=(0, 1))
        assert len(rows) > 200
        assert near_wall[np.floor(y / 0.05).astype(int) + 2, np.floor(x / 0.05).astype(int) + 2].mean() > 0.99
        assert not grid.is_blocked(3.0, 2.0, 0.3)

    def test_saved_map_loads_again(self, warehouse_slam, tmp_path):
        grid = warehouse_slam.build_map()
        grid.save_map(tmp_path / "my.map.yaml")
        loaded = GridWorld.from_map_yaml(tmp_path / "my.map.yaml")
        assert np.array_equal(loaded.occupied, grid.occupied)
        assert np.array_equal(loaded.free, grid.free)
        assert loaded.origin == pytest.approx(grid.origin)

    def test_scans_without_hits_are_rejected(self):
        with pytest.raises(ValueError, match="no lidar hits"):
            build_map(np.zeros((1, 3)), np.full((1, 4), np.inf), np.zeros(4))


class TestSlam:
    def test_start_pose_moves_the_whole_map(self, warehouse_run):
        start = np.array([1.0, -2.0, 0.7])
        plain, moved = Slam(warehouse_run.angles), Slam(warehouse_run.angles, start_pose=start)
        for odom_pose, scan in zip(warehouse_run.odom_poses[:100], warehouse_run.scans[:100]):
            plain.add_scan(odom_pose, scan)
            moved.add_scan(odom_pose, scan)
        assert len(moved.keyframe_scans) == len(moved.keyframe_poses) > 1
        assert moved.poses[0] == pytest.approx(start)
        # Not exactly the same, because the grid for scan matching now lies at an angle to the walls
        assert moved.poses[:, :2] == pytest.approx(compose(start, plain.poses)[:, :2], abs=0.1)

    def test_corrects_the_odometry_drift(self, warehouse_run, warehouse_slam):
        poses = compose(warehouse_run.true_poses[0], warehouse_slam.poses)
        assert rms_error(warehouse_run, warehouse_run.aligned_odom_poses) > 1.0
        assert rms_error(warehouse_run, poses) < 0.2
        assert warehouse_run.position_errors(poses)[-1] < 0.15

    def test_loop_closures_connect_the_same_place(self, warehouse_run, warehouse_slam):
        assert warehouse_slam.loop_closures
        for closure in warehouse_slam.loop_closures:
            assert closure.keyframe - closure.matched_keyframe > 100

    def test_loop_closure_can_be_turned_off(self, room_scenario):
        assert run_slam(run_scenario(room_scenario), SlamConfig(loop_closure=False)).loop_closures == []

    def test_does_not_use_the_true_poses(self, room_scenario):
        recording = run_scenario(room_scenario)
        blind = dataclasses.replace(recording, true_poses=np.full_like(recording.true_poses, np.nan))
        assert np.array_equal(run_slam(recording).poses, run_slam(blind).poses)

    def test_falls_back_to_odometry_without_lidar_hits(self, room_scenario):
        recording = run_scenario(room_scenario)
        empty = dataclasses.replace(recording, scans=np.full_like(recording.scans, np.inf))
        assert run_slam(empty).poses == pytest.approx(recording.odom_poses)

    def test_command_line(self, room_scenario, tmp_path):
        run, plot = tmp_path / "run.npz", tmp_path / "slam.png"
        run_scenario(room_scenario).save(run)
        args = ["slam", str(run), "--map", str(tmp_path / "map.yaml"), "--plot", str(plot)]
        result = CliRunner().invoke(cli_main, args)
        assert result.exit_code == 0, result.output
        assert "SLAM error" in result.output
        assert GridWorld.from_map_yaml(tmp_path / "map.yaml").occupied.any()
        assert plot.read_bytes().startswith(b"\x89PNG")

    def test_command_line_rejects_other_files(self, tmp_path):
        path = tmp_path / "run.npz"
        path.write_text("not a recording")
        result = CliRunner().invoke(cli_main, ["slam", str(path)])
        assert result.exit_code == 1
        assert "is not a recording" in result.output
