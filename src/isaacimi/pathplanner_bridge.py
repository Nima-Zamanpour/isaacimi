from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import ComputePathToPose, FollowPath
from nav_msgs.msg import Path
from rclpy.action import ActionClient
from rclpy.node import Node


@dataclass
class _ActiveGoals:
    compute_path: Optional[rclpy.action.client.ClientGoalHandle] = None
    follow_path: Optional[rclpy.action.client.ClientGoalHandle] = None


class PathPlannerBridge(Node):
    def __init__(self) -> None:
        super().__init__('pathplanner_bridge')

        self.declare_parameter('goal_topic', 'goal_pose')
        self.declare_parameter('compute_path_action', 'compute_path_to_pose')
        self.declare_parameter('follow_path_action', 'follow_path')
        self.declare_parameter('planner_id', '')
        self.declare_parameter('controller_id', '')
        self.declare_parameter('goal_checker_id', '')
        self.declare_parameter('cancel_on_new_goal', True)

        goal_topic = self.get_parameter('goal_topic').value
        self._planner_id = str(self.get_parameter('planner_id').value)
        self._controller_id = str(self.get_parameter('controller_id').value)
        self._goal_checker_id = str(self.get_parameter('goal_checker_id').value)
        self._cancel_on_new_goal = bool(self.get_parameter('cancel_on_new_goal').value)

        compute_path_action = str(self.get_parameter('compute_path_action').value)
        follow_path_action = str(self.get_parameter('follow_path_action').value)

        self._compute_path_client = ActionClient(self, ComputePathToPose, compute_path_action)
        self._follow_path_client = ActionClient(self, FollowPath, follow_path_action)
        self._active = _ActiveGoals()

        self._goal_sub = self.create_subscription(PoseStamped, goal_topic, self._on_goal, 10)

        self.get_logger().info(
            f'Listening for goals on {goal_topic!r}; actions: {compute_path_action!r} -> {follow_path_action!r}'
        )

    def _on_goal(self, msg: PoseStamped) -> None:
        if not msg.header.frame_id:
            self.get_logger().warning('Received goal_pose with empty frame_id; ignoring')
            return

        if self._cancel_on_new_goal:
            self._cancel_active_goals()

        self.get_logger().info(
            f'Received goal: frame={msg.header.frame_id} x={msg.pose.position.x:.3f} y={msg.pose.position.y:.3f}'
        )

        if not self._compute_path_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error('compute_path_to_pose action server not available')
            return

        goal = ComputePathToPose.Goal()
        goal.goal = msg
        goal.planner_id = self._planner_id
        goal.use_start = False

        send_future = self._compute_path_client.send_goal_async(goal)
        send_future.add_done_callback(self._on_compute_path_goal_response)

    def _on_compute_path_goal_response(self, future) -> None:
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('ComputePathToPose goal rejected')
            return

        self._active.compute_path = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_compute_path_result)

    def _on_compute_path_result(self, future) -> None:
        result = future.result().result
        path: Path = result.path
        if not path.poses:
            self.get_logger().error('Planner returned empty path')
            return

        self.get_logger().info(f'Got path with {len(path.poses)} poses; sending to controller')

        if not self._follow_path_client.wait_for_server(timeout_sec=2.0):
            self.get_logger().error('follow_path action server not available')
            return

        goal = FollowPath.Goal()
        goal.path = path
        goal.controller_id = self._controller_id
        goal.goal_checker_id = self._goal_checker_id

        send_future = self._follow_path_client.send_goal_async(goal)
        send_future.add_done_callback(self._on_follow_path_goal_response)

    def _on_follow_path_goal_response(self, future) -> None:
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('FollowPath goal rejected')
            return

        self._active.follow_path = goal_handle
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_follow_path_result)

    def _on_follow_path_result(self, future) -> None:
        status = future.result().status
        # ActionStatus codes are in action_msgs/msg/GoalStatus; we keep this log simple.
        self.get_logger().info(f'FollowPath finished with status={status}')
        self._active.follow_path = None

    def _cancel_active_goals(self) -> None:
        for name, handle in [('ComputePathToPose', self._active.compute_path), ('FollowPath', self._active.follow_path)]:
            if handle is None:
                continue
            try:
                self.get_logger().info(f'Canceling active {name} goal')
                handle.cancel_goal_async()
            except Exception as exc:
                self.get_logger().warning(f'Failed canceling {name} goal: {exc}')


def main() -> None:
    rclpy.init()
    node = PathPlannerBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
