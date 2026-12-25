# MuJoCo backend

`--backend mujoco` runs a blueprint in [MuJoCo](https://mujoco.org) instead of Isaac Sim, with the same robots, plugins and ROS 2 topics. It only needs Docker on Linux or WSL.

<p align="center">
  <img src="mujoco.png" alt="Three Dingo robots between warehouse shelves in MuJoCo. Coloured dots show where the lidar of each robot hits shelf legs, pallets, walls and the other robots" width="100%">
</p>

```bash
./run_mujoco.sh      # builds the image on first use and opens a shell in the container

python3 -m isaacimi.cli sim run examples/blueprints/dingo_3x_navigation.yaml --backend mujoco
```

`--headless` runs without a window, `--duration 60` stops after 60 simulated seconds, and `--speed 4` runs at four times real time.

Run `./run_mujoco.sh` in a second terminal to drive a robot and record data for [SLAM](slam.md):

```bash
python3 -m isaacimi.cli ros record --robot dingo1 -o dingo1.npz &
python3 -m isaacimi.cli ros drive --robot dingo1 4,1 4,14 -4.5,14 -4.5,-6 4,-6 4,1 4,8
kill -INT %1 && wait
python3 -m isaacimi.cli slam dingo1.npz --plot slam.png --map my_map.yaml
```

Or navigate with Nav2. The default map was made with the SLAM in this repository. With `slam:=true`, slam_toolbox builds a new one while driving, and with `slam:=isaacimi`, the SLAM in this repository does:

```bash
ros2 launch examples/launch/nav2_dingo.launch.py robot:=dingo1
ros2 action send_goal /dingo1/navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: -6.5, y: 4.0}, orientation: {w: 1.0}}}}"
```

The evorobot can also [carry shelves](shelf-transport.md).

## How it works

- **Models.** The USD files are converted when the simulation starts. The lidar sees the original meshes. For collisions, they are split into convex parts, so robots can drive under shelves. This takes up to a minute for a new model and is then remembered on disk.
- **Loose objects.** Rigid bodies in props, such as shelves and bins, can be pushed and lifted. Everything else is fixed.
- **Plugins.** The plugins that call Isaac Sim directly have a MuJoCo version with the same name and parameters in [plugins.py](../src/isaacimi/mujoco_sim/plugins.py), which is used automatically. Plugins that only use ROS 2 and `robot` work in both simulators.
- **Without ROS 2.** `MujocoSimulation` can be used directly from Python, also on Windows: `pip install -e ".[mujoco]"` (Python 3.11+).

## Limits

There are no textures and no camera, collision shapes can be off by about 1 cm, and `PointCloud2` lidars have 16 rows. `CmdVelKinematicPlugin` moves the robot in small jumps, so use `MecanumDrivePlugin` for robots that carry something.

---

[Back to the README](../README.md)
