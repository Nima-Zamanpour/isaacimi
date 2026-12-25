# Carrying shelves

Both examples run in the container of the [MuJoCo backend](mujoco.md): open every terminal with `./run_mujoco.sh`.

## With a known position

<p align="center">
  <img src="shelf_transport.gif" alt="The evorobot finds a shelf by its legs in the lidar scan, lowers itself, drives under the shelf, lifts it, carries it to another place and puts it down" width="90%">
  <br>
  <em>The node lowers the evorobot, drives it under a shelf, lifts the shelf and carries it away. (<a href="shelf_transport.mp4">Video</a>)</em>
</p>

```bash
python3 -m isaacimi.cli sim run examples/blueprints/evorobot_shelf_transport.yaml --backend mujoco

# in a second terminal: roughly where the shelf is, and where to put it (x, y, degrees)
python3 examples/nodes/shelf_transport_node.py --shelf 2.35 0.23 0 --to 3.45 -2.77 0
```

The [node](../examples/nodes/shelf_transport_node.py) only uses ROS topics:

1. It drives up to the shelf and finds its four legs in the lidar scan. The given position may be off by up to half a metre.
2. It lowers the robot by 5.6 cm through `lift_cmd`, drives under the shelf, and keeps correcting its position by the legs.
3. It raises the robot, which lifts the shelf 4 to 5 cm off the floor, and carries it to its new place.
4. It puts the shelf down, drives out, and measures where the shelf is now. In the example, it ends up less than 1 cm from its goal.

The robot stops when something is in its way. It drives in straight lines and does not plan a path around obstacles, so use `--via X Y` (more than once if needed) to lead it around them, or use Nav2 as described [below](#with-slam-and-nav2).

Without `--shelf`, the node waits for jobs on `/evorobot/shelf_transport/job` (`PoseArray`: the shelf, points on the way, the new place). It reports its progress on `/evorobot/shelf_transport/status`.

Nothing is attached or teleported: the motors of the lift carry the weight, the shelf is held by friction, and the bins lie loosely on it. Only the wheels are simplified, a limited force on the robot replaces their grip.

## With SLAM and Nav2

In the example above, the robot knows exactly where it is. Here, its odometry drifts as on a real robot, it has no map, and it plans its own way:

```bash
python3 -m isaacimi.cli sim run examples/blueprints/evorobot_shelf_navigation.yaml --backend mujoco

# in a second and third terminal
ros2 launch examples/launch/nav2_evorobot.launch.py
python3 examples/nodes/shelf_transport_node.py --nav2 --shelf 4.57 -2.77 0 --to 4.0 4.0 0
```

<p align="center">
  <img src="shelf_navigation.gif" alt="The evorobot carries a shelf around a row of other shelves, next to the map it builds while driving and the path planned by Nav2" width="90%">
  <br>
  <em>White: position from SLAM. Red: where the robot would be from odometry alone. Orange: the path planned by Nav2. (<a href="shelf_navigation.mp4">Video</a>)</em>
</p>

- **SLAM.** [slam_node.py](../examples/nodes/slam_node.py) runs the [SLAM of this repository](slam.md) live and publishes the map and the position for Nav2. `slam:=true` uses slam_toolbox instead.
- **Path planning.** Nav2 drives the long distances. Below the shelf and for the last metre, the node steers by the lidar itself.
- **What the lidar does not see.** It measures 20 cm above the floor, below the boards of shelves and the beams of racks. The empty robot therefore drives lowered, so that it fits under both. For a loaded robot, a [keep-out map](../scripts/make_keepout_map.py) closes the racks.
- **The load.** [load_filter_node.py](../examples/nodes/load_filter_node.py) removes the legs of the carried shelf from the scan. Otherwise they would end up in the map. Nav2 also gets the larger footprint.

In three test jobs of 13 to 19 m, the odometry was off by 0.25 to 0.7 m at the end. SLAM knew the position to 1.5 cm on average (slam_toolbox: 3 cm in one of these jobs), and the shelves ended up 2 to 3 cm from their goals.

Run this simulation in real time, because Nav2 controls the robot at a fixed rate of real time. If Nav2 or slam_toolbox report transforms that are too old in WSL, check that Windows synchronises its clock (Settings > Time & language): if it is wrong, the clock in WSL jumps back and forth.

---

[Back to the README](../README.md)
