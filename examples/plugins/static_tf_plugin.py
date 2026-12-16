from isaacimi.robot_plugin import ImiRobotPlugin

from geometry_msgs.msg import TransformStamped
from rclpy.time import Time
from tf2_ros import StaticTransformBroadcaster


class StaticTFPlugin(ImiRobotPlugin):
    """Publish a static TF transform once (parent_frame -> child_frame)."""

    def on_plugin_load(self, parent_frame: str, child_frame: str, translation, rotation):
        self.parent_frame = str(parent_frame)
        self.child_frame = str(child_frame)
        self.translation = translation
        self.rotation = rotation  # [w, x, y, z]

        self._sent = False
        self._broadcaster = StaticTransformBroadcaster(self.ros_node)

    def initialize(self, robot) -> None:
        if self._sent:
            return

        t = TransformStamped()
        t.header.stamp = Time(seconds=0, nanoseconds=0).to_msg()
        t.header.frame_id = self.parent_frame
        t.child_frame_id = self.child_frame
        t.transform.translation.x = float(self.translation[0])
        t.transform.translation.y = float(self.translation[1])
        t.transform.translation.z = float(self.translation[2])
        t.transform.rotation.w = float(self.rotation[0])
        t.transform.rotation.x = float(self.rotation[1])
        t.transform.rotation.y = float(self.rotation[2])
        t.transform.rotation.z = float(self.rotation[3])

        self._broadcaster.sendTransform(t)
        self._sent = True
