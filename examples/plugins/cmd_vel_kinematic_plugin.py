from isaacimi.robot_plugin import ImiRobotPlugin

import math
import numpy as np

from geometry_msgs.msg import Twist

import omni.usd
from pxr import UsdGeom


def _wrap_angle_rad(angle_rad: float) -> float:
    return ((angle_rad + math.pi) % (2 * math.pi)) - math.pi


def _quaternion_rotation_matrix(q_wxyz: np.ndarray) -> np.ndarray:
    """Quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    q0, q1, q2, q3 = q_wxyz
    r00 = 2 * (q0 * q0 + q1 * q1) - 1
    r01 = 2 * (q1 * q2 - q0 * q3)
    r02 = 2 * (q1 * q3 + q0 * q2)
    r10 = 2 * (q1 * q2 + q0 * q3)
    r11 = 2 * (q0 * q0 + q2 * q2) - 1
    r12 = 2 * (q2 * q3 - q0 * q1)
    r20 = 2 * (q1 * q3 - q0 * q2)
    r21 = 2 * (q2 * q3 + q0 * q1)
    r22 = 2 * (q0 * q0 + q3 * q3) - 1
    return np.array([[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]], dtype=float)


def _rpy_to_quaternion(rpy: np.ndarray) -> np.ndarray:
    """Roll/pitch/yaw (rad) -> quaternion [w, x, y, z]."""
    roll, pitch, yaw = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.array([w, x, y, z], dtype=float)


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Returns q2 * q1 (both [w, x, y, z])."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    w = w2 * w1 - x2 * x1 - y2 * y1 - z2 * z1
    x = w2 * x1 + x2 * w1 + y2 * z1 - z2 * y1
    y = w2 * y1 - x2 * z1 + y2 * w1 + z2 * x1
    z = w2 * z1 + x2 * y1 - y2 * x1 + z2 * w1
    return np.array([w, x, y, z], dtype=float)


def _get_world_pose_wxyz_for_prim(stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"Prim not found: {prim_path}")
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
    t = mat.ExtractTranslation()
    q = mat.ExtractRotationQuat()
    pos = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=float)
    quat = np.array([float(q.GetReal()), float(q.GetImaginary()[0]), float(q.GetImaginary()[1]), float(q.GetImaginary()[2])], dtype=float)
    return pos, quat


def _rot_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> quaternion [w,x,y,z]."""
    m00, m01, m02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    m10, m11, m12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
    m20, m21, m22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m21 - m12) / s
        y = (m02 - m20) / s
        z = (m10 - m01) / s
    elif (m00 > m11) and (m00 > m22):
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s
    quat = np.array([w, x, y, z], dtype=float)
    n = float(np.linalg.norm(quat))
    if n > 0.0:
        quat /= n
    return quat


class CmdVelKinematicPlugin(ImiRobotPlugin):
    """Applies cmd_vel by kinematically moving the robot in the world.

    This is a simulation shortcut when you don't have a wheel controller.
    It intentionally does NOT publish odom/TF; pair it with PoseOdometryPlugin.
    """

    def on_plugin_load(
        self,
        topic_name: str = "cmd_vel",
        yaw_offset_deg: float = 0.0,
        base_prim_path: str | None = None,
    ):
        self.lin_vel_cmd = np.zeros(3, dtype=float)
        self.ang_vel_cmd = np.zeros(3, dtype=float)
        self.yaw_offset_rad = math.radians(float(yaw_offset_deg))
        self.base_prim_path = str(base_prim_path) if base_prim_path else None

        self._stage = None
        self._t_root_base = None  # base origin position expressed in root frame
        self._r_root_base = None  # rotation matrix mapping base frame -> root frame

        self.ros_node.create_subscription(Twist, f"{topic_name}", self._twist_cb, 10)

    def _twist_cb(self, msg: Twist) -> None:
        self.lin_vel_cmd[0] = float(msg.linear.x)
        self.lin_vel_cmd[1] = float(msg.linear.y)
        self.lin_vel_cmd[2] = float(msg.linear.z)
        self.ang_vel_cmd[0] = float(msg.angular.x)
        self.ang_vel_cmd[1] = float(msg.angular.y)
        self.ang_vel_cmd[2] = float(msg.angular.z)

    def initialize(self, robot) -> None:
        # Compute constant root->base_link transform (in root frame) if a base prim is provided.
        if not self.base_prim_path:
            return

        self._stage = omni.usd.get_context().get_stage()
        # IMPORTANT: USD transforms often include scale in the hierarchy. We must ignore scale here and
        # compute a *rigid* transform using only translation+rotation, otherwise back-solving root pose
        # can shrink motion to ~0.
        root_pos, root_quat = robot.get_world_pose()
        root_pos = np.array([float(root_pos[0]), float(root_pos[1]), float(root_pos[2])], dtype=float)
        root_quat = np.array(root_quat, dtype=float)

        base_pos, base_quat = _get_world_pose_wxyz_for_prim(self._stage, self.base_prim_path)

        r_wr = _quaternion_rotation_matrix(root_quat)  # root -> world
        r_wb = _quaternion_rotation_matrix(base_quat)  # base -> world

        # base->root rotation
        self._r_root_base = r_wr.T.dot(r_wb)
        # base origin in root frame
        self._t_root_base = r_wr.T.dot(base_pos - root_pos)
        return

    def on_physics_step(self, robot, step_size: float) -> None:
        if step_size <= 0.0:
            return

        # Work in base pose (either root prim pose or a specified base_link prim pose).
        if self.base_prim_path:
            if (self._t_root_base is None) or (self._r_root_base is None):
                # If initialize didn't run (or failed), try again without breaking motion.
                try:
                    self.initialize(robot)
                except Exception as e:
                    self.ros_node.get_logger().warn(f"CmdVelKinematicPlugin: base_prim_path init failed ({e}); falling back to root pose")
                    self.base_prim_path = None

        root_pos, root_quat = robot.get_world_pose()
        root_pos = np.array([float(root_pos[0]), float(root_pos[1]), float(root_pos[2])], dtype=float)
        root_quat = np.array(root_quat, dtype=float)

        if self.base_prim_path and (self._t_root_base is not None) and (self._r_root_base is not None):
            r_wr = _quaternion_rotation_matrix(root_quat)  # root -> world
            r_wb = r_wr.dot(self._r_root_base)  # base -> world
            base_pos = root_pos + r_wr.dot(self._t_root_base)
            base_quat = _rot_to_quat_wxyz(r_wb)
        else:
            base_pos = root_pos
            base_quat = root_quat

        # Copy commands (do NOT mutate stored cmd arrays)
        lin_cmd = np.array(self.lin_vel_cmd, dtype=float)
        ang_cmd = np.array(self.ang_vel_cmd, dtype=float)

        # Optional constant yaw alignment between base_link and prim axes.
        if self.yaw_offset_rad != 0.0:
            cos_y = math.cos(self.yaw_offset_rad)
            sin_y = math.sin(self.yaw_offset_rad)
            vx = float(lin_cmd[0])
            vy = float(lin_cmd[1])
            lin_cmd[0] = cos_y * vx - sin_y * vy
            lin_cmd[1] = sin_y * vx + cos_y * vy

        # Integrate translation in world
        rot_w = _quaternion_rotation_matrix(base_quat)
        lin_world = rot_w.dot(lin_cmd)
        base_pos = base_pos + lin_world * float(step_size)

        # Integrate rotation about local axes (small-angle)
        dquat = _rpy_to_quaternion(ang_cmd * float(step_size))
        base_quat = _quaternion_multiply(base_quat, dquat)

        norm = float(np.linalg.norm(base_quat))
        if norm > 0.0:
            base_quat = base_quat / norm

        if self.base_prim_path and (self._t_root_base is not None) and (self._r_root_base is not None):
            # Back-solve root pose from integrated base pose using rigid transforms
            r_wb_new = _quaternion_rotation_matrix(base_quat)
            r_wr_new = r_wb_new.dot(self._r_root_base.T)
            root_quat_new = _rot_to_quat_wxyz(r_wr_new)
            root_pos_new = base_pos - r_wr_new.dot(self._t_root_base)
            robot.set_world_pose(root_pos_new, root_quat_new)
        else:
            robot.set_world_pose(base_pos, base_quat)
