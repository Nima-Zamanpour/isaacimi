import math
import re
import subprocess
import sys
import threading

import numpy as np
import pytest
from conftest import REPO_ROOT

pytest.importorskip("rclpy")
pytest.importorskip("mujoco")

from isaacimi import ros_tools  # noqa: E402
from isaacimi.mujoco_sim.runner import run_mujoco  # noqa: E402

BLUEPRINT = REPO_ROOT / "examples" / "blueprints" / "dingo_3x_navigation.yaml"


def test_interpolate_takes_the_short_way_around():
    path = np.array([[0.0, 0.0, 0.0, math.pi - 0.1], [1.0, 2.0, 4.0, -math.pi + 0.1]])
    x, y, yaw = ros_tools._interpolate(path, np.array([0.5]))[0]
    assert (x, y) == pytest.approx((1.0, 2.0))
    assert math.cos(yaw) == pytest.approx(-1.0)


def test_drive_and_record_a_simulated_robot():
    """The whole chain: simulator, plugins and topics, with one robot driving and being recorded."""
    simulation = threading.Thread(target=run_mujoco, args=(str(BLUEPRINT),), kwargs={"headless": True, "duration": 12.0})
    simulation.start()
    try:
        ros_tools.drive_waypoints("dingo1", [(3.0, 0.0)], "ground_truth", 0.5, 1.0)
        recording = ros_tools.record("dingo1", "scan", "odom", "ground_truth", duration=1.0)
    finally:
        simulation.join()
    assert recording.scans.shape[1] == 1024
    assert len(recording.scans) >= 8
    assert recording.true_poses[-1, :2] == pytest.approx([3.0, 0.0], abs=0.35)  # the lidar, after stopping
    ahead = np.abs(recording.angles).argmin()
    assert recording.scans[-1, ahead] == pytest.approx(9.412 - recording.true_poses[-1, 0], abs=0.05)


def test_missing_robot_is_reported():
    with pytest.raises(ros_tools.RosToolError, match="/nobody/scan"):
        ros_tools.record("nobody", "scan", "odom", "ground_truth", wait=1.0)


def test_shelf_transport_node():
    """The node finds a shelf that is not quite where it should be, and carries it to its new place."""
    blueprint = REPO_ROOT / "examples" / "blueprints" / "evorobot_shelf_transport.yaml"
    arguments = "sim run --backend mujoco --headless --duration 150 --speed 4".split()
    simulation = subprocess.Popen([sys.executable, "-m", "isaacimi.cli", *arguments, str(blueprint)])
    try:
        node = subprocess.run(
            [sys.executable, str(REPO_ROOT / "examples" / "nodes" / "shelf_transport_node.py")]
            + "--shelf 2.5 0.1 6 --to 3.45 -2.77 0".split(),
            capture_output=True,
            text=True,
            timeout=150,
        )
    finally:
        simulation.terminate()
        simulation.wait()
    assert node.returncode == 0, node.stderr
    distance = float(re.search(r"the shelf is ([\d.]+) cm", node.stderr)[1])
    assert distance < 3
