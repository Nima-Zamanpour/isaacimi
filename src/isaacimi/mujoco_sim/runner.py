"""Runs a blueprint in MuJoCo together with its plugins and ROS 2."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager, nullcontext

from rosgraph_msgs.msg import Clock

from ..robot_plugin import ImiRobotPlugin
from ..ros_manager import RosManager
from ..utils import load_subclasses_from_file, resolve_path_in_blueprint
from .plugins import REPLACEMENTS, to_stamp
from .simulation import MujocoSimulation


def load_plugin_classes(blueprint: dict, blueprint_path: str) -> dict[str, type[ImiRobotPlugin]]:
    """Load the plugins of a blueprint, using the MuJoCo version where there is one."""
    classes: dict[str, type[ImiRobotPlugin]] = {}
    for entry in blueprint.get("robot_plugins", []):
        names = entry["classes"]
        classes.update({name: REPLACEMENTS[name] for name in names if name in REPLACEMENTS})
        others = [name for name in names if name not in REPLACEMENTS]
        if others:
            path = resolve_path_in_blueprint(entry["filepath"], blueprint_path)
            try:
                classes.update(load_subclasses_from_file(path, ImiRobotPlugin, allowed_names=others))
            except ModuleNotFoundError as e:
                raise RuntimeError(
                    f"{', '.join(others)} in {path} cannot run in MuJoCo, because it imports '{e.name}'"
                ) from e
    return classes


def run_mujoco(
    blueprint_path: str, headless: bool | None = None, duration: float | None = None, speed: float = 1.0
) -> None:
    """Run a simulation until its window is closed, the duration is over or Ctrl+C is pressed.

    Args:
        blueprint_path: the blueprint to run
        headless: run without a window. Defaults to the setting in the blueprint.
        duration: simulated seconds to run for. Runs forever by default.
        speed: simulated seconds per real second, 0 for as fast as possible
    """
    simulation = MujocoSimulation(blueprint_path)
    blueprint = simulation.blueprint
    classes = load_plugin_classes(blueprint, blueprint_path)
    if headless is None:
        headless = blueprint["app"]["headless"]

    plugins = []  # (robot, plugin)
    for config in blueprint["scene"]["robots"]:
        for entry in config.get("plugins", []):
            plugin = classes[entry["class"]](config["name"])
            plugin.on_plugin_load(**entry.get("params", {}))
            plugins.append((simulation.robots[config["name"]], plugin))
    for robot, plugin in plugins:
        plugin.set_up_scene(robot, simulation)
    for robot, plugin in plugins:
        plugin.initialize(robot)

    node = RosManager.ensure_node("simulation")
    clock = node.create_publisher(Clock, "/clock", 10)
    for warning, count in simulation.import_warnings.items():
        node.get_logger().warning(f"USD import: {warning} ({count}x)")
    node.get_logger().info(f"Simulating {len(simulation.robots)} robots with {len(plugins)} plugins")

    window = nullcontext() if headless else _open_window(simulation)
    try:
        with window as view:
            _loop(simulation, plugins, clock, view, duration, speed)
    except KeyboardInterrupt:
        pass
    finally:
        for _, plugin in plugins:
            plugin.cleanup(simulation)
        RosManager.shutdown()


@contextmanager
def _open_window(simulation: MujocoSimulation):
    from mujoco import viewer

    others = set(threading.enumerate())
    with viewer.launch_passive(simulation.model, simulation.data) as view:
        drawing = set(threading.enumerate()) - others
        try:
            yield view
        finally:
            view.close()
            # Python would crash or hang if it exited while the window is still being drawn
            for thread in drawing:
                thread.join(timeout=5)


def _loop(simulation: MujocoSimulation, plugins: list, clock, view, duration, speed) -> None:
    frame_time = simulation.blueprint["world"]["rendering_dt"]
    next_frame = 0.0
    start = time.perf_counter()
    while duration is None or simulation.time < duration - 1e-9:
        now = simulation.time
        clock.publish(Clock(clock=to_stamp(now)))
        # Each call handles one message at most. Every node also gets the clock message from above, so there must be more
        # calls than nodes: one per robot, and the one of the simulation. Otherwise commands would wait and get lost.
        for _ in range(3 * (len(simulation.robots) + 1)):
            RosManager.spin_once()
        for robot, plugin in plugins:
            plugin.pre_physics_step(robot, simulation.step_index, now)
        with view.lock() if view else nullcontext():
            simulation.step()
            for robot, plugin in plugins:
                plugin.on_physics_step(robot, simulation.dt)
            simulation.update_poses()  # plugins may have moved a robot

        if view and simulation.time >= next_frame:
            if not view.is_running():
                return
            view.sync()
            next_frame += frame_time
        if speed > 0:
            ahead = start + simulation.time / speed - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
            elif ahead < -0.5:  # too slow for real time: carry on from here instead of rushing to catch up
                start -= ahead
