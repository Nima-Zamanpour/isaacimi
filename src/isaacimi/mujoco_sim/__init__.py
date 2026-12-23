"""Runs the same blueprints as Isaac Sim in MuJoCo, which needs no NVIDIA GPU.

    from isaacimi.mujoco_sim import MujocoSimulation

    simulation = MujocoSimulation("examples/blueprints/dingo_3x_warehouse_two_shelves.yaml")
    simulation.step()
    position, orientation = simulation.robots["dingo1"].get_world_pose()

Nothing in this package needs ROS 2, except for ``plugins`` and ``runner``.
"""

from .lidar import RayLidar
from .robot import MujocoRobot
from .simulation import MujocoSimulation

__all__ = ["MujocoRobot", "MujocoSimulation", "RayLidar"]
