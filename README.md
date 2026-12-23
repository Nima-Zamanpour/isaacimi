# Isaac IMI: Isaac Sim simulations made easy

[![CI](https://github.com/Nima-Zamanpour/isaacimi/actions/workflows/ci.yml/badge.svg)](https://github.com/Nima-Zamanpour/isaacimi/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.5.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/index.html)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-blue.svg)](https://docs.ros.org/en/humble/)
[![Python](https://img.shields.io/badge/python-3.10-blue.svg)](https://docs.python.org/3/whatsnew/3.10.html)

Isaac IMI is a small framework for running custom multi-robot simulations in NVIDIA Isaac Sim. You describe a scenario in a single YAML **blueprint** (environment, props, robots) and add behaviour through modular Python **plugins** that talk to ROS 2. The repository ships with example robots, a warehouse environment, a Nav2-based navigation setup and a ROS 2 → MQTT bridge.

<p align="center">
  <img src="docs/demo.gif" alt="The evorobot navigating autonomously between warehouse shelves in Isaac Sim (left) while RViz shows the lidar map and the planned path (right)" width="100%">
  <br>
  <em>Autonomous navigation: the evorobot follows a goal set in RViz (right) through the simulated warehouse (left).</em>
</p>

## Features

- **One YAML file per scenario.** Blueprints are checked against a schema, and every file they reference is checked too, before Isaac Sim starts. `isaacimi sim validate` runs the same checks without Isaac Sim.
- **Plugin system.** Plugins hook into the simulation lifecycle (load, scene setup, reset, every physics step), and each robot gets its own namespaced ROS 2 node.
- **Navigation.** SLAM mapping, AMCL localization and Nav2 path planning/control for the evorobot model.
- **Robot state.** A per-robot key/value store, used for example by the battery simulation.
- **MQTT bridge.** Forwards `/cmd_vel` and `/odom/filtered` as JSON to any MQTT broker.
- **2D simulator.** A NumPy-only simulator with a lidar and drifting wheel odometry, for working on SLAM on any laptop, without Isaac Sim, ROS 2 or a GPU.
- **Lidar SLAM from scratch.** Scan matching, loop closure with a pose graph and occupancy grid mapping in plain NumPy, measured against the true path.
- **Docker setup.** Isaac Sim 4.5, ROS 2 Humble, Nav2 and slam_toolbox in one image.

## Architecture

```mermaid
flowchart LR
    BP["Blueprint<br/>(YAML)"] --> CLI["isaacimi sim run"]
    CLI --> VAL["Validation<br/>schema + file checks"]
    VAL --> RUN["Sim runner"]

    subgraph SIM["Isaac Sim container"]
        RUN --> WORLD["World<br/>environment + props"]
        RUN --> TASK["Robot task<br/>(one per robot)"]
        TASK --> PLUG["Plugins<br/>controllers, sensors, battery"]
        PLUG <--> NODE["ROS 2 node<br/>one per robot"]
        NODE <--> NAV["Nav2 / SLAM / AMCL"]
    end

    subgraph BRIDGE["MQTT bridge container"]
        TR["Translator node<br/>ROS msg → JSON"] --> MC["mqtt_client"]
    end

    NODE -- "/cmd_vel, /odom/filtered" --> TR
    MC --> BROKER[("MQTT broker")]
```

Each robot in a blueprint becomes an Isaac Sim task. The task forwards the simulation lifecycle (scene setup, reset, every physics step) to the robot's plugins. All plugins on a robot share one ROS 2 node in the robot's namespace, and a single executor spins all the nodes in step with the simulation. Simulation time is published on `/clock`.

## Repository layout

```
├── src/isaacimi/          # Python package: CLI, blueprint schema, sim runner, plugin base class
│   ├── sim2d/             # lightweight 2D simulator
│   └── slam/              # 2D lidar SLAM in plain NumPy
├── examples/
│   ├── blueprints/        # ready-to-run simulation blueprints
│   ├── plugins/           # example robot plugins (controllers, sensors, battery, navigation)
│   ├── robots/            # robot USD assets (evorobot, Clearpath Dingo, dummy robot)
│   ├── environments/      # environment and prop USD assets
│   ├── maps/              # occupancy grid maps for localization/navigation and the 2D simulator
│   ├── sim2d/             # scenarios for the 2D simulator
│   └── config/            # Nav2 parameter overrides
├── pathplanner/           # ROS 2 package with planner/controller/AMCL configs
├── mqtt_bridge/           # ROS 2 → MQTT translator node and bridge config
├── docs/                  # demo media
├── scripts/               # install script, `isaacimi` CLI wrapper, 2D map generator
├── tests/                 # pytest suite (runs without Isaac Sim)
├── Dockerfile, compose.yaml
└── run_sim.sh, run_pipeline.sh
```

## Requirements

- Linux with an NVIDIA RTX GPU that meets the [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/requirements.html)
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Access to the `nvcr.io/nvidia/isaac-sim:4.5.0` image (log in to NGC with `docker login nvcr.io`)

## Quick start

```bash
git clone https://github.com/Nima-Zamanpour/isaacimi.git
cd isaacimi

# Build the image, start the container and open a shell in it
./run_sim.sh
```

Inside the container, run one of the example blueprints:

```bash
isaacimi sim run examples/blueprints/evorobot_warehouse.yaml
```

To check blueprints without launching the simulator:

```bash
isaacimi sim validate examples/blueprints/*.yaml
```

| Blueprint | What it shows |
|---|---|
| `evorobot_warehouse.yaml` | evorobot with lift control, three RTX lidars, joint states and battery |
| `evorobot_navigation.yaml` | evorobot with lidar, odometry and Nav2 navigation on a saved map |
| `dingo_3x_warehouse_two_shelves.yaml` | three Clearpath Dingo robots with differential drive control |

`src/`, `examples/`, `scripts/` and `pathplanner/` are mounted into the container, so you can edit them on the host without rebuilding the image.

## Writing a blueprint

A blueprint describes the app settings, the world and the scene. Paths are resolved relative to the blueprint file.

```yaml
# my_sim.yaml
app:
  headless: false
  renderer: RayTracedLighting   # or PathTracing
  livestream: false

world:
  stage_units_in_meters: 1.0
  physics_dt: 0.0166
  rendering_dt: 0.0166

scene:
  environment:
    usd_path: ../environments/warehouse_two_shelves.usd
    prim_path: /World/environment
  props:                        # optional
    - name: shelf
      usd_path: ../environments/shelf_group.usd
      prim_path: /World/shelf
      position: [0.8, 0.0, 0.0]
      orientation: [1, 0, 0, 0] # [w, x, y, z]
      scale: [1, 1, 1]
  robots:
    - name: robot1
      usd_path: ../robots/clearpath_dingo.usd
      prim_path: /World/robot1
      position: [0, 0, 0]
      orientation: [1, 0, 0, 0]
      plugins:
        - class: DifferentialControllerPlugin
          params:
            topic_name: cmd_vel
            wheel_radius: 0.0492
            wheel_base: 0.45232
            left_wheel_joint_name: left_wheel_joint
            right_wheel_joint_name: right_wheel_joint

robot_plugins:
  - filepath: ../plugins/differential_controller_plugin.py
    classes: [DifferentialControllerPlugin]
```

## Writing a plugin

Create a plugin by subclassing `ImiRobotPlugin`. Parameters from the blueprint are passed to `on_plugin_load`, and `self.ros_node` is a ROS 2 node namespaced under the robot's name.

```python
# my_plugins.py
from isaacimi.robot_plugin import ImiRobotPlugin
from std_msgs.msg import String

class SimpleSubscriber(ImiRobotPlugin):
    def on_plugin_load(self, topic="chatter"):
        self.last_msg = None
        self.ros_node.create_subscription(String, topic, self.callback, 1)

    def callback(self, msg: String) -> None:
        self.last_msg = msg.data

    def on_physics_step(self, robot, step_size) -> None:
        if self.last_msg is not None:
            print(f"{robot.name} heard: {self.last_msg}")
```

These lifecycle hooks are available: `on_plugin_load`, `set_up_scene`, `initialize` (after each reset), `cleanup` (before each reset), `pre_physics_step` and `on_physics_step`.

Each robot also exposes `robot.state`, a dictionary that plugins can use to keep values between physics steps:

```python
soc = float(robot.state.get("battery_soc", 1.0))
robot.state["battery_soc"] = max(0.0, soc - 0.001)
```

### Included plugins

| Plugin | File | Purpose |
|---|---|---|
| `DifferentialControllerPlugin` | `differential_controller_plugin.py` | Converts `cmd_vel` into wheel joint velocities |
| `CmdVelKinematicPlugin` | `cmd_vel_kinematic_plugin.py` | Moves the robot base kinematically from `cmd_vel` |
| `DummyRobotControllerPlugin` | `dummy_robot_plugins.py` | Twist and lift control, publishes odometry and TF |
| `JointPositionPlugin` | `joint_position_plugin.py` | Position control of joints (e.g. the lift) with speed and enable topics |
| `JointStatePublisherPlugin` | `joint_state_publisher_plugin.py` | Publishes `joint_states` |
| `PoseOdometryPlugin` | `pose_odometry_plugin.py` | Publishes `odom` and the `odom → base_link` TF from the simulated pose |
| `StaticTFPlugin` | `static_tf_plugin.py` | Publishes a static transform |
| `RTXLidarPlugin` | `sensor_plugins.py` | RTX lidar publishing `LaserScan` or `PointCloud2` |
| `BatteryPlugin` | `battery_plugin.py` | Simulates state of charge and voltage (faster drain while moving) and publishes a status string on `battery_state_info` |
| `DebugJointsPlugin` | `debug_joints_plugin.py` | Logs the robot's joint names at startup |
| `SLAMPlugin`, `LocalizationPlugin`, `FullNavigationPlugin`, `PathPlannerPlugin` | `navigation_stack_plugin.py` | Start slam_toolbox / AMCL / Nav2 alongside the simulation |

## Lift control (evorobot)

With `evorobot_warehouse.yaml` running, the lift is controlled through `JointPositionPlugin`:

```bash
# enable the lift and set its speed
ros2 topic pub --once /evorobot/lift_cmd_enable std_msgs/msg/Bool "data: true"
ros2 topic pub --once /evorobot/lift_cmd_speed std_msgs/msg/Float64MultiArray "data: [0.3]"

# lower the robot
ros2 topic pub --once /evorobot/lift_cmd std_msgs/msg/Float64MultiArray "data: [1.2, 1.2]"
# raise the robot
ros2 topic pub --once /evorobot/lift_cmd std_msgs/msg/Float64MultiArray "data: [0.0, 0.0]"
```

## Navigation

`evorobot_navigation.yaml` contains four navigation modes. Enable exactly one of them in the blueprint.

1. **Build a map.** Enable `SLAMPlugin`, then drive the robot around:
   ```bash
   ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/evorobot/cmd_vel
   ```
   Save the map:
   ```bash
   ros2 run nav2_map_server map_saver_cli -f /isaacimi/examples/maps/my_map --ros-args -r map:=/evorobot/map
   ```
2. **Navigate.** Point `map_yaml_file` at the saved map and enable `PathPlannerPlugin` (planner and controller only) or `FullNavigationPlugin` (the full Nav2 stack). Restart the simulation.
3. **Send goals.** Use RViz with the robot namespace remapped:
   ```bash
   rviz2 --ros-args -p use_sim_time:=true \
     -r /map:=/evorobot/map -r /goal_pose:=/evorobot/goal_pose -r /initialpose:=/evorobot/initialpose
   ```
   To see the full costmap in RViz, set the map display's *Durability Policy* to *Transient Local*.

Planner, controller and AMCL parameters for `PathPlannerPlugin` are in [pathplanner/config](pathplanner/config). The navigation processes write their logs to `/tmp/isaacimi_navstack_logs`.

<details>
<summary>Debugging commands</summary>

```bash
ros2 node list
ros2 topic hz /evorobot/scan
ros2 run tf2_ros tf2_echo map odom

# lifecycle state of the Nav2 nodes
ros2 lifecycle get /evorobot/controller_server
ros2 lifecycle get /evorobot/planner_server
ros2 lifecycle get /evorobot/map_server
ros2 lifecycle get /evorobot/amcl

# kill stale Nav2 processes before restarting
pkill -f 'nav2_|controller_server|planner_server|bt_navigator|behavior_server' || true
```
</details>

## 2D simulator (no Isaac Sim needed)

In the Isaac Sim examples, `PoseOdometryPlugin` publishes the exact simulated pose, so there is no drift for SLAM to correct. The 2D simulator has realistic odometry errors and records the true pose next to them, so you can measure how well a method works.

<p align="center">
  <img src="docs/sim2d.png" alt="Left: the true path of the robot through the simulated warehouse and the drifting odometry path. Right: the distorted map that results from placing the lidar scans with odometry only" width="100%">
</p>

It runs on Windows, macOS and Linux with Python 3.10+:

```bash
pip install -e ".[sim2d]"
python -m isaacimi.cli sim2d run examples/sim2d/warehouse_loop.yaml -o run.npz --plot run.png
```

`--noise none|low|medium|high` and `--seed` override the values in the scenario. The same seed always gives the same run.

A [scenario](examples/sim2d/warehouse_loop.yaml) sets the map, the route, the robot, the lidar and the odometry noise. Any map saved with `map_saver_cli` works. To change `warehouse_2d`, edit and run [make_warehouse_2d_map.py](scripts/make_warehouse_2d_map.py).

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

## SLAM from scratch

[src/isaacimi/slam](src/isaacimi/slam) is a 2D lidar SLAM written in plain NumPy. It is separate from the slam_toolbox setup used in Isaac Sim, and works on the recordings of the 2D simulator:

```bash
python -m isaacimi.cli slam run.npz --plot slam.png --map my_map.yaml
```

<p align="center">
  <img src="docs/slam.png" alt="Left: the distorted map from odometry alone. Right: the map from SLAM, where the estimated path lies on top of the true path" width="100%">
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

## ROS 2 → MQTT bridge

The bridge uses [ika-rwth-aachen/mqtt_client](https://github.com/ika-rwth-aachen/mqtt_client). [translator_node.py](mqtt_bridge/translator_node.py) converts `/cmd_vel` (`Twist`) and `/odom/filtered` (`Odometry`) into timestamped JSON strings, and the bridge publishes them to an MQTT broker.

1. Set your broker host and port in [mqtt_bridge/bridge_config.yaml](mqtt_bridge/bridge_config.yaml).
2. Start the bridge:
   ```bash
   ./run_pipeline.sh
   ```
3. Watch the messages with an MQTT client such as [MQTT Explorer](https://mqtt-explorer.com/).

To forward another topic:

1. Add it with its message type to `topics_to_translate` in `translator_node.py`, together with an `elif` branch that builds its payload. The translated topic is published as `<topic>_str`.
2. Add `<topic>_str` to `ros_topics` in `bridge_config.yaml`, with its own entry modelled on the existing ones.

## Installing without Docker

If Isaac Sim 4.5 and ROS 2 Humble are installed on the host, symlink Isaac Sim into the repository and install the package into Isaac Sim's Python environment:

```bash
ln -s /path/to/isaac-sim _isaac_sim
sudo ./scripts/install.sh      # also links the `isaacimi` command into /usr/local/bin
isaacimi sim run examples/blueprints/evorobot_warehouse.yaml
```

## Development

The blueprint loading, validation and CLI code does not depend on Isaac Sim or ROS 2. You can test it in any Python 3.10+ environment:

```bash
pip install -e ".[test]" ruff
pytest              # unit tests
ruff check .        # lint
python -m isaacimi.cli sim validate examples/blueprints/*.yaml
```

GitHub Actions runs the same steps on every push and pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Credits

Developed by **Adrián**, **Alonso**, **Niklas** and **Nima** for the course *IoT Platform for Engineering*.

Built on [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [ROS 2](https://docs.ros.org/en/humble/), [Nav2](https://docs.nav2.org/), [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox) and [ika-rwth-aachen/mqtt_client](https://github.com/ika-rwth-aachen/mqtt_client).

## License

The source code is released under the [MIT License](LICENSE). Third-party assets included in `examples/` (for example the Clearpath Dingo model) remain under their original licenses.
