"""The simulated world: scenery, robots and time."""

from __future__ import annotations

from math import ceil

import mujoco

from ..blueprint import is_urdf, validate_blueprint
from ..utils import resolve_path_in_blueprint
from .robot import MujocoRobot
from .usd_import import ModelBuilder

MAX_TIMESTEP = 0.002  # wheels need shorter steps than a blueprint usually asks for


class MujocoSimulation:
    """Loads a blueprint and moves it forward in steps of the ``physics_dt`` given there.

    Plugins are not part of this class. ``runner.run_mujoco`` adds them, together with ROS 2.
    """

    def __init__(self, blueprint_path: str) -> None:
        self.blueprint = validate_blueprint(blueprint_path)
        self.dt = self.blueprint["world"]["physics_dt"]
        self._substeps = ceil(self.dt / MAX_TIMESTEP - 1e-9)

        def resolve(path: str) -> str:
            return resolve_path_in_blueprint(path, blueprint_path)

        scene = self.blueprint["scene"]
        textures = resolve(scene["textures"]) if "textures" in scene else None
        builder = ModelBuilder(self.dt / self._substeps, textures)
        builder.add_scenery(resolve(scene["environment"]["usd_path"]), scene["environment"]["prim_path"])
        for prop in scene.get("props", []):
            builder.add_scenery(
                resolve(prop["usd_path"]),
                prop["prim_path"],
                prop.get("position"),
                prop.get("orientation"),
                prop.get("scale"),
            )
        infos = []
        for robot in scene["robots"]:
            path = resolve(robot["usd_path"])
            add = builder.add_arm if is_urdf(path) else builder.add_robot
            infos.append(add(path, robot["prim_path"], robot["name"], robot["position"], robot["orientation"]))
        self.model = builder.compile()
        self.data = mujoco.MjData(self.model)
        self.import_warnings = dict(builder.warnings)
        self.robots = {info.name: MujocoRobot(self.model, self.data, info, self.dt) for info in infos}
        self.step_index = 0
        self.update_poses()

    @property
    def time(self) -> float:
        """Simulated seconds since the start."""
        return self.data.time

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data, self._substeps)
        self.step_index += 1
        self.update_poses()

    def update_poses(self) -> None:
        """Bring the poses of all links up to date with the joints. ``step`` does this on its own."""
        mujoco.mj_kinematics(self.model, self.data)
