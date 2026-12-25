# Blueprints and plugins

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

Check it without starting a simulator:

```bash
isaacimi sim validate my_sim.yaml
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

## How a robot runs

Each robot in a blueprint becomes an Isaac Sim task. The task forwards the simulation lifecycle (scene setup, reset, every physics step) to the robot's plugins. All plugins on a robot share one ROS 2 node in the robot's namespace, and a single executor spins all the nodes in step with the simulation. Simulation time is published on `/clock`.

## Included plugins

| Plugin | File | Purpose |
|---|---|---|
| `DifferentialControllerPlugin` | `differential_controller_plugin.py` | Converts `cmd_vel` into wheel joint velocities |
| `CmdVelKinematicPlugin` | `cmd_vel_kinematic_plugin.py` | Moves the robot base kinematically from `cmd_vel` |
| `MecanumDrivePlugin` | `mecanum_drive_plugin.py` | Drives in any direction with limited force, so that the robot can carry a load (needs MuJoCo) |
| `NoisyOdometryPlugin` | `noisy_odometry_plugin.py` | Odometry with the errors of real wheel encoders, for robots that can drive in any direction |
| `DummyRobotControllerPlugin` | `dummy_robot_plugins.py` | Twist and lift control, publishes odometry and TF |
| `JointPositionPlugin` | `joint_position_plugin.py` | Position control of joints (e.g. the lift) with speed and enable topics |
| `JointStatePublisherPlugin` | `joint_state_publisher_plugin.py` | Publishes `joint_states` |
| `PoseOdometryPlugin` | `pose_odometry_plugin.py` | Publishes `odom` and the `odom → base_link` TF from the simulated pose |
| `WheelOdometryPlugin` | `wheel_odometry_plugin.py` | Publishes `odom` and its TF from the wheel angles, with the drift of a real robot |
| `StaticTFPlugin` | `static_tf_plugin.py` | Publishes a static transform |
| `RTXLidarPlugin` | `sensor_plugins.py` | RTX lidar publishing `LaserScan` or `PointCloud2` |
| `BatteryPlugin` | `battery_plugin.py` | Simulates state of charge and voltage (faster drain while moving) and publishes a status string on `battery_state_info` |
| `DebugJointsPlugin` | `debug_joints_plugin.py` | Logs the robot's joint names at startup |
| `SLAMPlugin`, `LocalizationPlugin`, `FullNavigationPlugin`, `PathPlannerPlugin` | `navigation_stack_plugin.py` | Start slam_toolbox / AMCL / Nav2 alongside the simulation |

---

[Back to the README](../README.md)
