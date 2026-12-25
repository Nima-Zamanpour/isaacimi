# SLAM from scratch

[src/isaacimi/slam](../src/isaacimi/slam) is a 2D lidar SLAM written in plain NumPy. It is separate from the slam_toolbox setup used in Isaac Sim. It works on recordings of the 2D simulator and of ROS 2 robots (`ros record`), or live as a [ROS 2 node](../examples/nodes/slam_node.py):

```bash
python -m isaacimi.cli slam run.npz --plot slam.png --map my_map.yaml
```

<p align="center">
  <img src="slam.png" alt="Left: the distorted map from odometry alone. Right: the map from SLAM, where the estimated path lies on top of the true path" width="100%">
</p>

1. **Scan matching.** Each new keyframe is aligned with the last few by Gauss-Newton on a likelihood field. Points on a wall only count at right angles to it, so corridors are not shortened.
2. **Loop closure.** When the robot returns to a known place, a search over position and heading finds how the old and new scans fit together.
3. **Pose graph.** Every loop closure is spread over the whole trajectory. Closures that contradict the rest of the graph lose their influence.
4. **Mapping.** The corrected keyframes are combined into an occupancy grid, which is saved in the map format of Nav2.

Position error at the end of the 86 m example drive, averaged over four seeds:

| Lidar | Odometry noise | Odometry only | Scan matching | With loop closure |
|---|---|---|---|---|
| 360 beams, 12 m range, 1 cm noise | medium | 2.49 m | 0.04 m | 0.02 m |
| 360 beams, 12 m range, 1 cm noise | high | 5.18 m | 0.05 m | 0.03 m |
| 180 beams, 5 m range, 3 cm noise, 10 % dropouts | medium | 2.49 m | 0.22 m | 0.10 m |
| 180 beams, 5 m range, 3 cm noise, 10 % dropouts | high | 5.18 m | 0.26 m | 0.10 m |

It can also run online, one scan at a time:

```python
from isaacimi.slam import Slam

slam = Slam(angles)
pose = slam.add_scan(odom_pose, scan)  # current x, y, yaw, relative to the first pose
grid = slam.build_map()
```

The pose graph is solved with dense matrices, which is fast enough for runs with up to about a thousand keyframes (one every 0.3 m or 10°).

---

[Back to the README](../README.md)
