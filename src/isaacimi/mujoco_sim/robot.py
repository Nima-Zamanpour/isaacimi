"""A robot in MuJoCo that plugins can use like the ``ImiRobot`` of Isaac Sim."""

from __future__ import annotations

import mujoco
import numpy as np

from .usd_import import RobotModel


class MujocoRobot:
    """Offers the parts of Isaac Sim's ``Robot`` that plugins use, plus access to the poses of its links.

    Orientations are quaternions [w, x, y, z], joint angles are in radians.
    """

    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, info: RobotModel, step_time: float = 1 / 60
    ) -> None:
        self._model, self._data = model, data
        self.name = info.name
        self.prim_path = info.prim_path
        self.state: dict = {}  # shared between plugins, e.g. for the battery level
        self.dof_names = list(info.dof_names)

        self._frames: dict = {}  # prim path -> what find_frame says
        self._step_time = step_time  # between two calls of a plugin
        self._root_to_prim = info.root_to_prim
        self._base_pose = info.base_pose  # only for arms, which cannot move away
        if info.root_body is not None:
            root = model.body(info.root_body)
            self._root_id = root.id
            self._free_qpos = int(model.jnt_qposadr[root.jntadr[0]])
            self._free_qvel = int(model.jnt_dofadr[root.jntadr[0]])

        own = [i for i in range(model.nu) if model.actuator(i).name.startswith(info.prim_path + "/")]
        actuators = [i for i in own if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT]
        self._suction = {model.actuator(i).name.rpartition("/")[2]: i for i in own if i not in actuators}
        joints = model.actuator_trnid[actuators, 0] if actuators else np.empty(0, dtype=int)
        self._actuators = np.array(actuators, dtype=int)
        self._qpos, self._qvel = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self._position_targets = np.zeros(self.num_dof)
        self._velocity_targets = np.zeros(self.num_dof)

    # Pose of the robot and its links

    def get_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Position and orientation of the robot prim."""
        if self._base_pose is not None:
            return self._base_pose[0].copy(), self._base_pose[1].copy()
        pose = self._free_pose() @ self._root_to_prim
        return pose[:3, 3].copy(), _to_quaternion(pose[:3, :3])

    def set_world_pose(self, position=None, orientation=None) -> None:
        """Move the robot instantly. Its velocity does not change."""
        if self._base_pose is not None:
            raise ValueError(f"Robot '{self.name}' is fixed in place")
        old_position, old_orientation = self.get_world_pose()
        pose = _to_matrix(
            old_position if position is None else position, old_orientation if orientation is None else orientation
        ) @ np.linalg.inv(self._root_to_prim)
        self._data.qpos[self._free_qpos : self._free_qpos + 3] = pose[:3, 3]
        self._data.qpos[self._free_qpos + 3 : self._free_qpos + 7] = _to_quaternion(pose[:3, :3])

    def get_prim_pose(self, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
        """Position and orientation of a link of the robot or of a frame on it, given by its prim path."""
        kind, index = self._find_frame(prim_path)
        if kind == mujoco.mjtObj.mjOBJ_BODY:
            return self._data.xpos[index].copy(), self._data.xquat[index].copy()
        return self._data.site_xpos[index].copy(), _to_quaternion(self._data.site_xmat[index])

    def get_center_of_mass(self, prim_path: str) -> np.ndarray:
        """Position of the centre of mass of any rigid body in the scene, also of props."""
        kind, index = self._find_frame(prim_path)
        if kind != mujoco.mjtObj.mjOBJ_BODY:
            raise ValueError(f"'{prim_path}' is not a rigid body")
        return self._data.xipos[index].copy()

    def _find_frame(self, prim_path: str) -> tuple[mujoco.mjtObj, int]:
        if prim_path not in self._frames:
            self._frames[prim_path] = find_frame(self._model, prim_path)
        return self._frames[prim_path]

    def _own_body(self, link: str) -> int:
        return self._find_frame(f"{self.prim_path}/{link}")[1]

    def find_bodies(self, prefix: str) -> list[str]:
        """Prim paths of all rigid bodies in the scene that start with a prefix."""
        names = (self._model.body(i).name for i in range(self._model.nbody))
        return [name for name in names if name.startswith(prefix)]

    def get_linear_velocity(self) -> np.ndarray:
        """Velocity of the root link in world coordinates."""
        if self._base_pose is not None:
            return np.zeros(3)
        return self._data.qvel[self._free_qvel : self._free_qvel + 3].copy()

    def set_linear_velocity(self, velocity) -> None:
        self._data.qvel[self._free_qvel : self._free_qvel + 3] = velocity

    def get_angular_velocity(self) -> np.ndarray:
        """Angular velocity of the root link in world coordinates."""
        if self._base_pose is not None:
            return np.zeros(3)
        return self._free_pose()[:3, :3] @ self._data.qvel[self._free_qvel + 3 : self._free_qvel + 6]

    def set_angular_velocity(self, velocity) -> None:
        local = self._free_pose()[:3, :3].T @ np.asarray(velocity, dtype=float)
        self._data.qvel[self._free_qvel + 3 : self._free_qvel + 6] = local

    def drive_base(self, velocity, max_force: float, max_torque: float) -> None:
        """Push the root link towards a velocity (forwards, sideways, turning), for the duration of the next step.

        This stands in for wheels that can drive in every direction. As with real wheels, the force is limited, so
        the robot can carry things but cannot drive through them. ``make_frictionless`` its wheels first.
        """
        forwards, sideways, turning = velocity
        rotation = self._free_pose()[:3, :3]
        x_axis = rotation[:2, 0] / np.linalg.norm(rotation[:2, 0])
        wanted = forwards * x_axis + sideways * np.array([-x_axis[1], x_axis[0]])
        # A gain that removes a third of the error per step is stable, whether the robot is loaded or not
        gains = self._model.dof_M0[[self._free_qvel, self._free_qvel + 5]] / (3 * self._step_time)
        speed = self._data.qvel[self._free_qvel : self._free_qvel + 6]  # turning is given in the frame of the robot
        force = gains[0] * (wanted - speed[:2])
        force *= min(1.0, max_force / max(float(np.linalg.norm(force)), 1e-9))
        torque = gains[1] * (turning - rotation[2] @ speed[3:])
        self._data.xfrc_applied[self._root_id] = [*force, 0, 0, 0, np.clip(torque, -max_torque, max_torque)]

    def make_frictionless(self, link_names) -> None:
        """Let links slide freely, given their names, e.g. ``bl_roller_link``."""
        for name in link_names:
            matches = [i for i in range(self._model.nbody) if self._is_own_link(i, name)]
            if not matches:
                raise ValueError(f"Robot '{self.name}' has no link '{name}'")
            for body in matches:
                first = self._model.body_geomadr[body]
                self._model.geom_friction[first : first + self._model.body_geomnum[body]] = [1e-5, 0, 0]

    def _is_own_link(self, body: int, name: str) -> bool:
        path = self._model.body(body).name
        return path.startswith(self.prim_path + "/") and path.endswith("/" + name)

    def _free_pose(self) -> np.ndarray:
        start = self._free_qpos
        return _to_matrix(self._data.qpos[start : start + 3], self._data.qpos[start + 3 : start + 7])

    # Joints

    @property
    def num_dof(self) -> int:
        """Number of joints. The free movement of the robot does not count."""
        return len(self.dof_names)

    def get_dof_index(self, dof_name: str) -> int:
        if dof_name not in self.dof_names:
            raise ValueError(f"Robot '{self.name}' has no joint '{dof_name}'. It has: {', '.join(self.dof_names)}")
        return self.dof_names.index(dof_name)

    def get_joint_positions(self) -> np.ndarray:
        return self._data.qpos[self._qpos].copy()

    def set_joint_positions(self, positions) -> None:
        """Move the joints instantly and hold them there."""
        self._data.qpos[self._qpos] = positions
        self.set_joint_targets(positions=positions)

    def get_joint_velocities(self) -> np.ndarray:
        return self._data.qvel[self._qvel].copy()

    def set_joint_velocities(self, velocities) -> None:
        """Set the speed of the joints instantly and hold it."""
        self._data.qvel[self._qvel] = velocities
        self.set_joint_targets(velocities=velocities)

    def set_joint_targets(self, positions=None, velocities=None) -> None:
        """Set what the motors of all joints aim for. How hard they try is set by the drives in the USD file."""
        if positions is not None:
            self._position_targets[:] = positions
        if velocities is not None:
            self._velocity_targets[:] = velocities
        stiffness, damping = -self._model.actuator_biasprm[self._actuators, 1:3].T
        self._data.ctrl[self._actuators] = stiffness * self._position_targets + damping * self._velocity_targets

    # Suction cups

    def set_suction(self, link: str, on: bool) -> None:
        """Switch a suction cup on or off. It only pulls at things that it touches."""
        self._data.ctrl[self._suction_cup(link)] = float(on)

    def is_holding(self, link: str) -> bool:
        """Whether a suction cup is on and touches something that is not part of the robot."""
        cup = self._suction_cup(link)
        if self._data.ctrl[cup] <= 0 or not self._data.ncon:
            return False
        body = self._model.actuator_trnid[cup, 0]
        return bool((self._model.geom_bodyid[self._data.contact.geom] == body).any())

    def _suction_cup(self, link: str) -> int:
        if link not in self._suction:
            raise ValueError(f"Robot '{self.name}' has no suction cup '{link}'")
        return self._suction[link]

    # Conveyors

    def set_belt_velocity(self, link: str, velocity) -> None:
        """Let the surface of a link move with a velocity, given in the frame of the link, while the link stays."""
        body = self._own_body(link)
        first = self._model.body_geomadr[body]
        for geom in range(first, first + self._model.body_geomnum[body]):
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, self._model.geom_quat[geom])
            self._model.geom_surfacevel[geom, :3] = rotation.reshape(3, 3).T @ np.asarray(velocity, dtype=float)
            self._wake_things_on(geom)

    def set_color(self, link: str, rgba) -> None:
        """Change the colour of a link, for example of a lamp."""
        body = self._own_body(link)
        first = self._model.body_geomadr[body]
        self._model.geom_rgba[first : first + self._model.body_geomnum[body]] = rgba

    def _wake_things_on(self, geom: int) -> None:
        """MuJoCo lets things sleep that lie still. A belt that starts to move does not wake them up."""
        model, data = self._model, self._data
        free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        centres = data.xipos[model.jnt_bodyid[free]] - data.geom_xpos[geom]
        local = centres @ data.geom_xmat[geom].reshape(3, 3)
        near = (np.abs(local) < model.geom_aabb[geom, 3:] + [0.0, 0.0, 0.5]).all(axis=1)
        data.qvel[model.jnt_dofadr[free[near]] + 2] += 1e-9

    def is_beam_blocked(self, link: str, length: float) -> bool:
        """Whether something interrupts a light beam that starts at a link and points along its x axis."""
        body = self._own_body(link)
        direction = self._data.xmat[body].reshape(3, 3)[:, 0]
        hit, distance = np.empty(1, dtype=np.int32), np.empty(1)
        # This one ignores everything that is further away than the length, so it is faster than mj_ray
        mujoco.mj_multiRay(
            self._model, self._data, self._data.xpos[body], direction, None, True, body, hit, distance, None, 1, length
        )
        return bool(hit[0] >= 0 and distance[0] < length)


def find_frame(model: mujoco.MjModel, prim_path: str) -> tuple[mujoco.mjtObj, int]:
    """Find a link or frame by its prim path. Isaac Sim accepts paths without the leading slash, so this does too."""
    path = "/" + prim_path.strip("/")
    for kind in (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_SITE):
        index = mujoco.mj_name2id(model, kind, path)
        if index >= 0:
            return kind, index
    # A robot file with an extra level, such as evorobot_v1.usd, has /World/evorobot/evorobot/base_footprint instead of
    # /World/evorobot/base_footprint. Accept the short form if only one frame fits.
    parts = path.split("/")
    robot, rest = "/".join(parts[:3]) + "/", "/" + "/".join(parts[3:])
    if len(parts) > 3:
        matches = [(mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
        matches += [(mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
        names = ((kind, i, mujoco.mj_id2name(model, kind, i) or "") for kind, i in matches)
        matches = [(kind, i) for kind, i, name in names if name.startswith(robot) and name.endswith(rest)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"No robot has a link or frame called '{path}'")


def _to_quaternion(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, dtype=float).ravel())
    return quaternion


def _to_matrix(position, orientation) -> np.ndarray:
    rotation = np.empty(9)
    orientation = np.asarray(orientation, dtype=float)
    mujoco.mju_quat2Mat(rotation, orientation / np.linalg.norm(orientation))
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation.reshape(3, 3), position
    return pose
