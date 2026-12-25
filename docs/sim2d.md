# 2D simulator

In the Isaac Sim examples, `PoseOdometryPlugin` publishes the exact simulated pose, so there is no drift for SLAM to correct. The 2D simulator has realistic odometry errors and records the true pose next to them, so you can measure how well a method works.

<p align="center">
  <img src="sim2d.png" alt="Left: the true path of the robot through the simulated warehouse and the drifting odometry path. Right: the distorted map that results from placing the lidar scans with odometry only" width="100%">
</p>

It runs on Windows, macOS and Linux with Python 3.10+:

```bash
pip install -e ".[sim2d]"
python -m isaacimi.cli sim2d run examples/sim2d/warehouse_loop.yaml -o run.npz --plot run.png
```

`--noise none|low|medium|high` and `--seed` override the values in the scenario. The same seed always gives the same run.

A [scenario](../examples/sim2d/warehouse_loop.yaml) sets the map, the route, the robot, the lidar and the odometry noise. Any map saved with `map_saver_cli` works. To change `warehouse_2d`, edit and run [make_warehouse_2d_map.py](../scripts/make_warehouse_2d_map.py).

Load a recording in Python:

```python
from isaacimi.sim2d import Recording

run = Recording.load("run.npz")
run.scans         # (N, beams) lidar ranges in metres, inf where nothing was hit
run.angles        # (beams,) beam directions relative to the robot
run.odom_poses    # (N, 3) x, y, yaw from the wheel odometry, starting at zero
run.true_poses    # (N, 3) x, y, yaw in the map frame, for evaluation only

run.position_errors(run.aligned_odom_poses)  # error of each pose in metres
```

The simulator is kept simple: the world is flat and static, the robot is a disc with differential drive, and all beams of a scan are measured at the same instant.

---

[Back to the README](../README.md)
