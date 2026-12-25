import math
import re
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import REPO_ROOT

pytest.importorskip("rclpy")
pytest.importorskip("mujoco")

import rclpy  # noqa: E402
import rosgraph_msgs.msg  # noqa: E402
import std_msgs.msg  # noqa: E402
from geometry_msgs.msg import Point32, PolygonStamped, TransformStamped  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

from isaacimi import ros_tools  # noqa: E402
from isaacimi.mujoco_sim.clock import ClockProcess  # noqa: E402
from isaacimi.mujoco_sim.plugins import Rate  # noqa: E402
from isaacimi.mujoco_sim.runner import run_mujoco  # noqa: E402
from isaacimi.ros_manager import RosManager  # noqa: E402

BLUEPRINT = REPO_ROOT / "examples" / "blueprints" / "dingo_3x_navigation.yaml"


def test_interpolate_takes_the_short_way_around():
    path = np.array([[0.0, 0.0, 0.0, math.pi - 0.1], [1.0, 2.0, 4.0, -math.pi + 0.1]])
    x, y, yaw = ros_tools._interpolate(path, np.array([0.5]))[0]
    assert (x, y) == pytest.approx((1.0, 2.0))
    assert math.cos(yaw) == pytest.approx(-1.0)


def test_simulation_provides_the_time_and_handles_all_waiting_messages():
    RosManager.provide_time()
    nodes = [RosManager.ensure_node(name) for name in ("one", "two")]
    received = []
    publishers = [nodes[0].create_publisher(std_msgs.msg.Float64, f"/value{i}", 1) for i in range(5)]
    for i in range(5):
        nodes[1].create_subscription(std_msgs.msg.Float64, f"/value{i}", lambda m: received.append(m.data), 1)
    try:
        for _ in range(100):  # until they have found each other
            if all(publisher.get_subscription_count() for publisher in publishers):
                break
            time.sleep(0.05)
        for i, publisher in enumerate(publishers):
            publisher.publish(std_msgs.msg.Float64(data=float(i)))
        time.sleep(0.2)
        RosManager.set_time(12.5)
        RosManager.spin_waiting()
        assert sorted(received) == [0, 1, 2, 3, 4]
        assert [node.get_clock().now().nanoseconds for node in nodes] == [12_500_000_000] * 2
    finally:
        RosManager.shutdown()


def test_clock_process_publishes_the_time():
    rclpy.init()
    node = rclpy.create_node("listener")
    times = []
    node.create_subscription(
        rosgraph_msgs.msg.Clock, "/clock", lambda m: times.append(m.clock.sec + m.clock.nanosec * 1e-9), 10
    )
    clock = ClockProcess()
    try:
        for step in range(1000):
            clock.publish(step * 0.01)
            rclpy.spin_once(node, timeout_sec=0.01)
            if len(times) > 20:
                break
    finally:
        clock.close()
        node.destroy_node()
        rclpy.shutdown()
    assert len(times) > 20
    assert times == sorted(times)
    assert times[-1] == pytest.approx(step * 0.01, abs=0.1)


def test_rate_skips_steps_evenly():
    halved, every = Rate(50), Rate(None)
    steps = [i * 0.01 for i in range(100)]
    assert [halved.is_due(now) for now in steps] == [True, False] * 50
    assert all(every.is_due(now) for now in steps)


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


def test_load_filter_removes_only_the_load():
    rclpy.init()
    sys.path.insert(0, str(REPO_ROOT / "examples" / "nodes"))
    try:
        from load_filter_node import LoadFilter

        node = LoadFilter("robot")
        published = []
        node.publisher = SimpleNamespace(publish=published.append)
        mount = TransformStamped()
        mount.header.frame_id, mount.child_frame_id = "robot/base_link", "robot/lidar"
        mount.transform.translation.x, mount.transform.rotation.w = 0.3, 1.0
        node.tf_buffer.set_transform_static(mount, "test")
        # Ahead, left, behind and right of the lidar
        ranges = [0.5, 0.4, 0.6, math.inf]
        scan = LaserScan(angle_increment=math.pi / 2, range_min=0.1, range_max=50.0, ranges=ranges)
        scan.header.frame_id = "robot/lidar"

        load = PolygonStamped()
        load.header.frame_id = "robot/base_link"
        node.on_load(load)
        node.on_scan(scan)
        assert list(published[-1].ranges) == pytest.approx(ranges)

        corners = [(0.4, 0.5), (0.4, -0.5), (-0.4, -0.5), (-0.4, 0.5)]
        load.polygon.points = [Point32(x=x, y=y) for x, y in corners]
        node.on_load(load)
        node.on_scan(scan)
        assert list(published[-1].ranges) == pytest.approx([0.5, 0.0, 0.0, math.inf])
        node.destroy_node()
    finally:
        sys.path.pop(0)
        rclpy.try_shutdown()


def test_shelf_transport_with_slam_and_nav2(tmp_path):
    """With drifting odometry, the robot carries a shelf to the other side of a row of shelves."""
    examples = REPO_ROOT / "examples"
    simulation = f"-m isaacimi.cli sim run --backend mujoco --headless {examples}/blueprints/evorobot_shelf_navigation.yaml"
    commands = {
        "simulation": [sys.executable, *simulation.split()],
        "nav2": ["ros2", "launch", str(examples / "launch" / "nav2_evorobot.launch.py")],
    }
    logs = {name: open(tmp_path / f"{name}.txt", "w") for name in commands}
    processes = [
        subprocess.Popen(command, stdout=logs[name], stderr=subprocess.STDOUT) for name, command in commands.items()
    ]
    try:
        node = subprocess.run(
            [sys.executable, str(examples / "nodes" / "shelf_transport_node.py")]
            + "--nav2 --shelf 4.57 -2.77 0 --to 4.0 4.0 0".split(),
            capture_output=True,
            text=True,
            timeout=240,
        )
    finally:
        for process in reversed(processes):
            process.send_signal(signal.SIGINT)
        for process in processes:
            process.wait(timeout=30)
        for log in logs.values():
            log.close()
    assert node.returncode == 0, node.stderr
    distance = float(re.search(r"the shelf is ([\d.]+) cm", node.stderr)[1])
    assert distance < 8
