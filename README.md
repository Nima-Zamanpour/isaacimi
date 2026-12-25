<div align="center">

# Isaac IMI

**Multi-robot warehouse simulations with ROS 2, each described in a single YAML file.**

Runs in NVIDIA Isaac Sim, or in MuJoCo on a laptop without an NVIDIA GPU.

[![CI](https://github.com/Nima-Zamanpour/isaacimi/actions/workflows/ci.yml/badge.svg)](https://github.com/Nima-Zamanpour/isaacimi/actions/workflows/ci.yml)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-4.5-76B900)](docs/isaac-sim.md)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2-orange)](docs/mujoco.md)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-22314E)](https://docs.ros.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

[Quick start](#quick-start) · [Examples](#examples) · [Results](#results) · [How it works](#how-it-works) · [Documentation](#documentation)

<br>

<a href="docs/shelf-transport.md"><img src="docs/shelf_navigation.gif" alt="The evorobot drives under a shelf, lifts it and carries it around a row of other shelves, next to the map it builds while driving and the path planned by Nav2" width="100%"></a>

<em>The evorobot slips under a shelf, lifts it and carries it around the others. It builds its map while driving (top right)<br>and plans its own way. Red outline: where it would think it is without SLAM.</em>

</div>

## Highlights

<table>
<tr>
<td width="50%" valign="top">
<b>Autonomous navigation in Isaac Sim</b><br>
Mapping, localization and path planning with slam_toolbox, AMCL and Nav2. Goals are set in RViz.<br><br>
<a href="docs/isaac-sim.md"><img src="docs/demo.gif" alt="The evorobot drives between warehouse shelves in Isaac Sim, next to RViz with the lidar map and the planned path"></a>
</td>
<td width="50%" valign="top">
<b>Lidar SLAM from scratch</b><br>
Scan matching, loop closure and mapping in plain NumPy, on recordings or live in ROS 2.<br><br>
<a href="docs/slam.md"><img src="docs/slam.png" alt="Left: the distorted map from odometry alone. Right: the map from SLAM, where the estimated path lies on top of the true path"></a>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<b>Several robots, no NVIDIA GPU</b><br>
The MuJoCo backend runs the same blueprints, plugins and ROS 2 topics, for example in WSL.<br><br>
<a href="docs/mujoco.md"><img src="docs/mujoco.png" alt="Three Dingo robots between warehouse shelves in MuJoCo, with coloured dots where their lidars hit"></a>
</td>
<td width="50%" valign="top">
<b>2D simulator</b><br>
A lidar and drifting wheel odometry in NumPy, for testing SLAM on any computer without ROS 2.<br><br>
<a href="docs/sim2d.md"><img src="docs/sim2d.png" alt="Left: the true path of the robot and the drifting odometry path. Right: the distorted map that results from odometry alone"></a>
</td>
</tr>
</table>

Also included: a [plugin system](docs/blueprints-and-plugins.md) for controllers, sensors and batteries, and an [MQTT bridge](docs/mqtt-bridge.md) that forwards robot data to any broker.

## Quick start

```bash
git clone https://github.com/Nima-Zamanpour/isaacimi.git
cd isaacimi
```

Then pick a simulator:

| | Isaac Sim | MuJoCo | 2D simulator |
|---|---|---|---|
| **Good for** | realistic sensors and rendering | robots that navigate and carry things | working on SLAM |
| **Needs** | Linux, NVIDIA RTX GPU, Docker | Linux or WSL, Docker | Python 3.10+ |
| **ROS 2** | Humble | Jazzy | not needed |
| **Guide** | [isaac-sim.md](docs/isaac-sim.md) | [mujoco.md](docs/mujoco.md) | [sim2d.md](docs/sim2d.md) |

**Isaac Sim**

```bash
./run_sim.sh        # builds the image and opens a shell in the container
isaacimi sim run examples/blueprints/evorobot_warehouse.yaml
```

**MuJoCo**

```bash
./run_mujoco.sh     # builds the image and opens a shell in the container
python3 -m isaacimi.cli sim run examples/blueprints/dingo_3x_navigation.yaml --backend mujoco
```

**2D simulator and SLAM**

```bash
pip install -e ".[sim2d]"
python -m isaacimi.cli sim2d run examples/sim2d/warehouse_loop.yaml -o run.npz --plot run.png
python -m isaacimi.cli slam run.npz --plot slam.png --map my_map.yaml
```

## Examples

| Blueprint | What it shows | Isaac Sim | MuJoCo |
|---|---|:---:|:---:|
| [evorobot_warehouse](examples/blueprints/evorobot_warehouse.yaml) | evorobot with lift control, three lidars, joint states and battery | ✓ | ✓ |
| [evorobot_navigation](examples/blueprints/evorobot_navigation.yaml) | evorobot with lidar, odometry and Nav2 on a saved map | ✓ | ✓ ¹ |
| [dingo_3x_warehouse_two_shelves](examples/blueprints/dingo_3x_warehouse_two_shelves.yaml) | three Clearpath Dingo robots with differential drive | ✓ | ✓ |
| [dingo_3x_navigation](examples/blueprints/dingo_3x_navigation.yaml) | three Dingos with lidar and drifting wheel odometry, for SLAM and Nav2 | ² | ✓ |
| [evorobot_shelf_transport](examples/blueprints/evorobot_shelf_transport.yaml) | evorobot that lifts and carries shelves | – | ✓ |
| [evorobot_shelf_navigation](examples/blueprints/evorobot_shelf_navigation.yaml) | the same with drifting odometry, for SLAM and Nav2 | – | ✓ |

<sub>¹ Driving and lidar work, Nav2 is untested there. ² Made for MuJoCo, untested in Isaac Sim.</sub>

To let the evorobot carry a shelf as in the animation above, open three terminals with `./run_mujoco.sh` and run one command in each:

```bash
python3 -m isaacimi.cli sim run examples/blueprints/evorobot_shelf_navigation.yaml --backend mujoco
```
```bash
ros2 launch examples/launch/nav2_evorobot.launch.py
```
```bash
python3 examples/nodes/shelf_transport_node.py --nav2 --shelf 4.57 -2.77 0 --to 4.0 4.0 0
```

## Results

All errors are measured against the true position in the simulator.

| Test | Odometry only | With SLAM |
|---|:---:|:---:|
| 86 m drive in the 2D simulator, medium noise: error at the end | 2.49 m | **0.02 m** |
| The same with high noise | 5.18 m | **0.03 m** |
| Carrying a shelf 13 to 19 m in MuJoCo | 0.25 to 0.7 m at the end | **0.015 m** on average |

In the carrying tests, the shelves ended up **2 to 3 cm** from their goals. The details are in the pages on [SLAM](docs/slam.md) and [carrying shelves](docs/shelf-transport.md).

## How it works

```mermaid
flowchart LR
    BP["<b>Blueprint</b><br/>environment, props,<br/>robots, plugins"] --> VAL["<b>Validation</b><br/>schema and files"]

    subgraph SIM["Simulator"]
        ISAAC["Isaac Sim"]
        MUJOCO["MuJoCo"]
    end

    VAL --> SIM
    SIM <--> PLUG["<b>Plugins</b><br/>drive, lidar, lift,<br/>odometry, battery"]
    PLUG <--> ROS(("ROS 2<br/>topics"))
    ROS <--> NAV["Nav2 and SLAM"]
    ROS <--> SHELF["Shelf transport"]
    ROS --> MQTT["MQTT bridge"]
```

A **blueprint** describes the environment, the robots and their plugins. It is checked before the simulator starts, including every file it refers to:

```yaml
scene:
  environment:
    usd_path: ../environments/warehouse_two_shelves.usd
    prim_path: /World/environment
  robots:
    - name: robot1
      usd_path: ../robots/clearpath_dingo.usd
      prim_path: /World/robot1
      position: [0, 0, 0]
      plugins:
        - class: SimpleSubscriber
          params: {topic: chatter}
```

A **plugin** adds behaviour to a robot. It can act at every physics step, and uses ROS 2 in the namespace of its robot:

```python
class SimpleSubscriber(ImiRobotPlugin):
    def on_plugin_load(self, topic="chatter"):
        self.ros_node.create_subscription(String, topic, self.callback, 1)

    def callback(self, msg):
        print("heard:", msg.data)
```

Complete examples and the list of included plugins are in [Blueprints and plugins](docs/blueprints-and-plugins.md).

## Documentation

| Page | Content |
|---|---|
| [Blueprints and plugins](docs/blueprints-and-plugins.md) | Write your own scenarios and robot behaviour, list of included plugins |
| [Isaac Sim](docs/isaac-sim.md) | Requirements, navigation, lift control, installation without Docker |
| [MuJoCo backend](docs/mujoco.md) | Options, driving and recording, Nav2, how models are converted, limits |
| [Carrying shelves](docs/shelf-transport.md) | How the evorobot finds, lifts and carries shelves, with and without SLAM and Nav2 |
| [2D simulator](docs/sim2d.md) | Scenarios, odometry noise, loading recordings in Python |
| [SLAM from scratch](docs/slam.md) | How it works, accuracy, use from Python |
| [MQTT bridge](docs/mqtt-bridge.md) | Setup, forwarding more topics |

<details>
<summary><b>Repository layout</b></summary>

```
├── src/isaacimi/          # Python package: CLI, blueprint schema, sim runner, plugin base class
│   ├── mujoco_sim/        # MuJoCo backend: USD import, robots, lidar, plugins
│   ├── sim2d/             # lightweight 2D simulator
│   └── slam/              # 2D lidar SLAM in plain NumPy
├── examples/
│   ├── blueprints/        # ready-to-run simulation blueprints
│   ├── plugins/           # example robot plugins (controllers, sensors, battery, navigation)
│   ├── nodes/             # ROS 2 nodes that use the robots
│   ├── robots/            # robot USD assets (evorobot, Clearpath Dingo, dummy robot)
│   ├── environments/      # environment and prop USD assets
│   ├── maps/              # occupancy grid maps for localization/navigation and the 2D simulator
│   ├── sim2d/             # scenarios for the 2D simulator
│   ├── launch/            # Nav2 for the MuJoCo backend
│   └── config/            # Nav2 parameters
├── pathplanner/           # ROS 2 package with planner/controller/AMCL configs
├── mqtt_bridge/           # ROS 2 → MQTT translator node and bridge config
├── docs/                  # guides and demo media
├── scripts/               # install script, `isaacimi` CLI wrapper, map generators
├── tests/                 # pytest suite (runs without Isaac Sim)
├── docker/                # image for the MuJoCo backend
├── Dockerfile, compose.yaml
└── run_sim.sh, run_mujoco.sh, run_pipeline.sh
```
</details>

## Development

The blueprint loading, validation and CLI code does not depend on Isaac Sim or ROS 2. You can test it in any Python 3.10+ environment:

```bash
pip install -e ".[test]" ruff
pytest              # unit tests
ruff check .        # lint
python -m isaacimi.cli sim validate examples/blueprints/*.yaml
```

The tests of the MuJoCo backend are skipped unless it is installed (`pip install -e ".[test,mujoco]"`). Those that need ROS 2 run in its container: `./run_mujoco.sh python3 -m pytest`.

GitHub Actions runs these steps, except for the ROS 2 tests, on every push and pull request ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Credits

Developed by **Adrián**, **Alonso**, **Niklas** and **Nima** for the course *IoT Platform for Engineering*.

Built on [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim), [ROS 2](https://docs.ros.org/en/humble/), [Nav2](https://docs.nav2.org/), [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox) and [ika-rwth-aachen/mqtt_client](https://github.com/ika-rwth-aachen/mqtt_client).

## License

The source code is released under the [MIT License](LICENSE). Third-party assets included in `examples/` (for example the Clearpath Dingo model) remain under their original licenses.
