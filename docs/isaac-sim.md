# Isaac Sim

## Requirements

- Linux with an NVIDIA RTX GPU that meets the [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/requirements.html)
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- Access to the `nvcr.io/nvidia/isaac-sim:4.5.0` image (log in to NGC with `docker login nvcr.io`)

## Start

```bash
./run_sim.sh      # builds the image, starts the container and opens a shell in it

isaacimi sim run examples/blueprints/evorobot_warehouse.yaml
```

`src/`, `examples/`, `scripts/` and `pathplanner/` are mounted into the container, so you can edit them on the host without rebuilding the image.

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

Planner, controller and AMCL parameters for `PathPlannerPlugin` are in [pathplanner/config](../pathplanner/config). The navigation processes write their logs to `/tmp/isaacimi_navstack_logs`.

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

## Installing without Docker

If Isaac Sim 4.5 and ROS 2 Humble are installed on the host, symlink Isaac Sim into the repository and install the package into Isaac Sim's Python environment:

```bash
ln -s /path/to/isaac-sim _isaac_sim
sudo ./scripts/install.sh      # also links the `isaacimi` command into /usr/local/bin
isaacimi sim run examples/blueprints/evorobot_warehouse.yaml
```

---

[Back to the README](../README.md)
