#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
import json

class TranslatorNode(Node):
    def __init__(self):
        super().__init__('translator_node')

        self.pub_dict = {}

        self.topics_to_translate = {
            '/cmd_vel': Twist,
            '/odom/filtered': Odometry,
        }

        for topic_name, msg_type in self.topics_to_translate.items():
            self.pub_dict[topic_name] = self.create_publisher(
                String,
                f"{topic_name}_str",
                10
            )
            self.create_subscription(
                msg_type,
                topic_name,
                lambda msg, t=topic_name: self.translate_callback(msg, t),
                10
            )

        self.get_logger().info("Translator node started with translator timestamps.")

    def translate_callback(self, msg, topic_name):
        # Translator-side timestamp (ROS time, sim or real)
        now = self.get_clock().now().to_msg()
        timestamp_ms = now.sec * 1000 + now.nanosec / 1000000
        timestamp = {
            "timestamp": timestamp_ms,
            "source": "translator_receive_time"
        }

        if isinstance(msg, Twist):
            payload = {
                "timestamp": timestamp,
                "type": "cmd_vel",
                "linear": {
                    "x": msg.linear.x,
                    "y": msg.linear.y,
                    "z": msg.linear.z
                },
                "angular": {
                    "x": msg.angular.x,
                    "y": msg.angular.y,
                    "z": msg.angular.z
                }
            }

        elif isinstance(msg, Odometry):
            payload = {
                "timestamp": timestamp,
                "type": "odom_filtered",
                "position": {
                    "x": msg.pose.pose.position.x,
                    "y": msg.pose.pose.position.y,
                    "z": msg.pose.pose.position.z
                },
                "orientation": {
                    "x": msg.pose.pose.orientation.x,
                    "y": msg.pose.pose.orientation.y,
                    "z": msg.pose.pose.orientation.z,
                    "w": msg.pose.pose.orientation.w
                },
                "linear_velocity": {
                    "x": msg.twist.twist.linear.x,
                    "y": msg.twist.twist.linear.y,
                    "z": msg.twist.twist.linear.z
                },
                "angular_velocity": {
                    "x": msg.twist.twist.angular.x,
                    "y": msg.twist.twist.angular.y,
                    "z": msg.twist.twist.angular.z
                }
            }

        else:
            payload = {
                "timestamp": timestamp,
                "raw": str(msg)
            }

        self.pub_dict[topic_name].publish(
            String(data=json.dumps(payload))
        )


def main(args=None):
    rclpy.init(args=args)
    node = TranslatorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
