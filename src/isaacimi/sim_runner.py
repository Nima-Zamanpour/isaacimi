from typing import Dict, Type

from scipy.spatial.transform import Rotation as R

from .blueprint import validate_blueprint
from .utils import resolve_path_in_blueprint
from isaacimi.robot_plugin import ImiRobotPlugin
from isaacimi.utils import load_subclasses_from_file

def run_sim(blueprint_path: str):
    # Load, validate and normalize the blueprint before starting Isaac Sim
    blueprint = validate_blueprint(blueprint_path)

    # The SimulationApp needs to start before importing any packages from isaac.core, otherwise a ModuleNotFoundError is raised
    from isaacsim import SimulationApp
    import carb
    app_config = {
        "headless": blueprint["app"]["headless"],
        "renderer": blueprint["app"]["renderer"],
    }
    simulation_app = SimulationApp(app_config)


    # Add user-defined robot_plugins to the plugin registry
    plugin_registry: Dict[str, Type[ImiRobotPlugin]] = dict()
    plugin_file_extensions = {".py"}
    for entry in blueprint.get("robot_plugins", []):
        try:
            filepath = resolve_path_in_blueprint(entry["filepath"], blueprint_path, allowed_extensions=plugin_file_extensions)
            carb.log_info(f"Loading plugins from: {filepath}")
            plugins = load_subclasses_from_file(filepath, ImiRobotPlugin, allowed_names=entry["classes"])
            carb.log_info(f"Loaded plugins: {list(plugins.keys())}")
            plugin_registry.update(plugins)
        except Exception as e:
            carb.log_error(f"Failed to load plugins from {entry['filepath']}: {e}")
            import traceback
            traceback.print_exc()
            raise
    carb.log_info(f"User defined robot_plugins: {list(plugin_registry.keys())}")


    from isaacsim.core.api import World
    world = World(blueprint["world"]["stage_units_in_meters"])
    world.set_simulation_dt(physics_dt=blueprint["world"]["physics_dt"], rendering_dt=blueprint["world"]["rendering_dt"])


    # Enable Isaac Sim extensions
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.ros2.bridge")
    if blueprint["app"]["livestream"]:
        enable_extension("omni.kit.livestream.webrtc")


    # Create an action graph that publishes the simulation time to the /clock topic
    import omni.graph.core as og
    try:
        og.Controller.edit(
            {"graph_path": "/ActionGraph", "evaluator_name": "execution"},
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                    ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                    ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ],
                og.Controller.Keys.CONNECT: [
                    ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"), # Connecting execution of OnPlaybackTick node to PublishClock to automatically publish each frame
                    ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"), # Connecting simulationTime data of ReadSimTime to PublishClock node
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("PublishClock.inputs:topicName", "/clock"), # Assigning topic name to PublishClock node
                ],
            },
        )
    except Exception as e:
        carb.log_error(f"Failed to create the /clock publisher graph: {e}")


    usd_file_extensions = {".usd", ".usda"}
    # Add the environment to the scene
    from isaacsim.core.utils.stage import add_reference_to_stage
    add_reference_to_stage(usd_path=resolve_path_in_blueprint(blueprint["scene"]["environment"]["usd_path"], blueprint_path, allowed_extensions=usd_file_extensions), prim_path=blueprint["scene"]["environment"]["prim_path"])

    # Add environmental props to the scene
    for prop_config in blueprint["scene"].get("props", []):
        import omni.usd
        from pxr import UsdGeom

        # Ensure the target prim exists and is Xform-typed so xform ops (including scale) are applied reliably
        stage = omni.usd.get_context().get_stage()
        try:
            stage.DefinePrim(prop_config["prim_path"], "Xform")
        except Exception:
            # If the prim already exists, DefinePrim will raise; that's fine — we’ll proceed
            pass

        # Add the referenced asset under the target prim
        prop_usd_path = resolve_path_in_blueprint(prop_config["usd_path"], blueprint_path, allowed_extensions=usd_file_extensions)
        add_reference_to_stage(usd_path=prop_usd_path, prim_path=prop_config["prim_path"])

        prim = stage.GetPrimAtPath(prop_config["prim_path"])
        if not prim:
            continue

        xform_api = UsdGeom.XformCommonAPI(prim)

        if "position" in prop_config:
            xform_api.SetTranslate(tuple(prop_config["position"]))

        if "orientation" in prop_config:
            quat = prop_config["orientation"]  # [w, x, y, z]
            euler_deg = R.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz", degrees=True)
            xform_api.SetRotate(tuple(euler_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

        if "scale" in prop_config:
            xform_api.SetScale(tuple(prop_config["scale"]))

    # Add the robots to the scene
    import numpy as np
    from isaacimi.imi_robot import ImiRobot
    from isaacimi.robot_task import ImiRobotTask
    for robot_config in blueprint["scene"]["robots"]:
        robot = ImiRobot(
            robot_config["prim_path"],
            robot_config["name"],
            resolve_path_in_blueprint(robot_config["usd_path"], blueprint_path, allowed_extensions=usd_file_extensions),
            np.array(robot_config["position"]),
            np.array(robot_config["orientation"])
        )
        plugins = [(plugin_registry[plugin["class"]](robot.name), plugin.get("params", {})) for plugin in robot_config.get("plugins", [])]

        robot_task = ImiRobotTask(robot, plugins)
        world.add_task(robot_task)


    # physics get initialized when world.reset() is called
    # internally performs one physics step
    world.reset()


    # register the physics_callback for each robot task
    # should be done after the first world.reset() is called to prevent the on_physics_step callback (in plugins) from being called before physics are initialized
    for task_name, task_obj in world.get_current_tasks().items():
        world.add_physics_callback(f"{task_name}_physics_callback", task_obj.on_physics_step)


    from isaacimi.ros_manager import RosManager
    reset_needed = False
    while simulation_app.is_running():
        RosManager.spin_once()
        world.step(render=True)
        if world.is_stopped() and not reset_needed:
            reset_needed = True
        if world.is_playing() and reset_needed:
            world.reset()
            reset_needed = False

    simulation_app.close()
    RosManager.shutdown()
