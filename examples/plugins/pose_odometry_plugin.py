from isaacimi.robot_plugin import ImiRobotPlugin

import math

import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from tf2_ros import TransformBroadcaster

import omni.usd
from pxr import Gf, UsdGeom


def _quat_to_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = q_wxyz
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    """Yaw (rad) -> quaternion [w, x, y, z] with roll=pitch=0."""
    return np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)], dtype=float)


def _get_world_pose_wxyz_for_prim(stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
    prim = stage.GetPrimAtPath(prim_path)
    if not prim:
        raise ValueError(f"Prim not found: {prim_path}")

    xformable = UsdGeom.Xformable(prim)
    mat: Gf.Matrix4d = xformable.ComputeLocalToWorldTransform(0.0)
    t = mat.ExtractTranslation()
    q: Gf.Quatd = mat.ExtractRotationQuat()
    pos = np.array([float(t[0]), float(t[1]), float(t[2])], dtype=float)
    quat = np.array([float(q.GetReal()), float(q.GetImaginary()[0]), float(q.GetImaginary()[1]), float(q.GetImaginary()[2])], dtype=float)
    return pos, quat


class PoseOdometryPlugin(ImiRobotPlugin):
    """Publishes /odom and TF (odom->base_link) from simulated pose.

    This is a simulation shortcut so Nav2/AMCL/SLAM have the TF chain they expect.
    """

    def on_plugin_load(
        self,
        topic_name: str = "odom",
        odom_frame_id: str = "odom",
        base_frame_id: str = "base_link",
        publish_tf: bool = True,
        yaw_offset_deg: float = 0.0,
        pose_prim_path: str | None = None,
    ):
        self.topic_name = str(topic_name)
        self.odom_frame_id = str(odom_frame_id)
        self.base_frame_id = str(base_frame_id)
        self.publish_tf = bool(publish_tf)
        self.yaw_offset_rad = math.radians(float(yaw_offset_deg))
        self.pose_prim_path = str(pose_prim_path) if pose_prim_path else None

        self.odom_pub = self.ros_node.create_publisher(Odometry, self.topic_name, 10)
        self.tf_broadcaster = TransformBroadcaster(self.ros_node) if self.publish_tf else None

        self._prev_time = None
        self._prev_pos = None
        self._prev_yaw = None

        self._stage = None

    def initialize(self, robot) -> None:
        # Resolve the stage once physics is initialized.
        self._stage = omni.usd.get_context().get_stage()
        if self.pose_prim_path:
            prim = self._stage.GetPrimAtPath(self.pose_prim_path)
            if not prim:
                raise ValueError(f"PoseOdometryPlugin: pose_prim_path not found: {self.pose_prim_path}")
        return

    def pre_physics_step(self, robot, time_step_index: int, simulation_time: float) -> None:
        if self.pose_prim_path:
            if self._stage is None:
                self._stage = omni.usd.get_context().get_stage()
            pos, quat = _get_world_pose_wxyz_for_prim(self._stage, self.pose_prim_path)
        else:
            pos, quat = robot.get_world_pose()
            pos = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=float)
            quat = np.array(quat, dtype=float)

        yaw_raw = float(_quat_to_yaw(np.array(quat, dtype=float)))
        yaw = yaw_raw + self.yaw_offset_rad
        quat_yaw = _yaw_to_quat_wxyz(yaw)

        if self._prev_time is None:
            self._prev_time = float(simulation_time)
            self._prev_pos = pos
            self._prev_yaw = yaw
            return

        dt = float(simulation_time) - float(self._prev_time)
        if dt <= 0.0:
            return

        dpos = pos - self._prev_pos
        vx_world = float(dpos[0] / dt)
        vy_world = float(dpos[1] / dt)

        # Rotate world velocity into base_link frame for Odometry twist
        # Twist should be local to the robot.
        cy = math.cos(-yaw)
        sy = math.sin(-yaw)
        vx_local = cy * vx_world - sy * vy_world
        vy_local = sy * vx_world + cy * vy_world

        # yaw rate (wrap to [-pi, pi])
        dyaw = yaw - float(self._prev_yaw)
        dyaw = (dyaw + math.pi) % (2 * math.pi) - math.pi
        wz = float(dyaw / dt)

        seconds = int(simulation_time)
        nanoseconds = int((simulation_time - seconds) * 1e9)
        stamp = Time(seconds=seconds, nanoseconds=nanoseconds).to_msg()

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.odom_frame_id
        msg.child_frame_id = self.base_frame_id
        msg.pose.pose.position.x = float(pos[0])
        msg.pose.pose.position.y = float(pos[1])
        # Nav2/AMCL are 2D; keep odom pose planar to avoid injecting Z / roll / pitch.
        msg.pose.pose.position.z = 0.0
        msg.pose.pose.orientation.w = float(quat_yaw[0])
        msg.pose.pose.orientation.x = float(quat_yaw[1])
        msg.pose.pose.orientation.y = float(quat_yaw[2])
        msg.pose.pose.orientation.z = float(quat_yaw[3])
        msg.twist.twist.linear.x = vx_local
        msg.twist.twist.linear.y = vy_local
        msg.twist.twist.linear.z = 0.0  # planar assumption for local twist used by nav
        msg.twist.twist.angular.z = wz
        self.odom_pub.publish(msg)

        if self.tf_broadcaster is not None:
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.odom_frame_id
            t.child_frame_id = self.base_frame_id
            t.transform.translation.x = float(pos[0])
            t.transform.translation.y = float(pos[1])
            t.transform.translation.z = 0.0
            t.transform.rotation.w = float(quat_yaw[0])
            t.transform.rotation.x = float(quat_yaw[1])
            t.transform.rotation.y = float(quat_yaw[2])
            t.transform.rotation.z = float(quat_yaw[3])
            self.tf_broadcaster.sendTransform(t)

        self._prev_time = float(simulation_time)
        self._prev_pos = pos
        self._prev_yaw = yaw
