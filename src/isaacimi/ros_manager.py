import time

import rclpy
from rclpy.clock_type import ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.context import Context
from rclpy.time import Time

try:
    # Waits for events instead of checking every subscription in each call. That matters with many robots.
    from rclpy.experimental import EventsExecutor
except ImportError:  # older versions of ROS 2
    EventsExecutor = None

class RosManager:
    """A static utility container for managing ROS nodes in the simulation.

    Note: One executor is used to execute all ROS nodes in the simulation.

    Warning: the RosManager is not instantiable
    """
    _nodes = {}
    _init = False
    _executor = None
    _context = None
    _provides_time = False

    def __new__(cls, *args, **kwargs):
        raise TypeError("Cannot instantiate RosManager")
    
    @classmethod
    def ensure_node(cls, robot_name: str) -> Node:
        """Return the ROS node corresponding to the specified robot name in the simulation.

        If a ROS node does not exist for the specified robot, instantiate one and add it to the registry. Otherwise, return the existing node from the registry.

        Args:
            robot_name (str): the name of the robot the ROS node belongs to

        Returns:
            Node: the ROS node instance
        """
        if not cls._init:
            cls._context = Context()
            rclpy.init(context=cls._context)
            cls._executor = (EventsExecutor or MultiThreadedExecutor)(context=cls._context)
            cls._init = True
        if robot_name not in cls._nodes:
            node = Node(
                node_name = "isaacsim_node",
                namespace=f"/{robot_name}",
                cli_args=[
                    "--ros-args",
                    "--remap", "tf:=/tf",
                    "--remap", "tf_static:=/tf_static",
                    "--remap", "/tf:=/tf",
                    "--remap", "/tf_static:=/tf_static",
                ],
                context = cls._context
            )
            if cls._provides_time:
                node.get_clock().handle.set_ros_time_override_is_enabled(True)
            else:
                node.set_parameters([
                    Parameter('use_sim_time', Parameter.Type.BOOL, True)
                ])
            cls._executor.add_node(node)
            cls._nodes[robot_name] = node
        return cls._nodes[robot_name]
    
    @classmethod
    def provide_time(cls) -> None:
        """Announce that the simulation in this process sets the time of all nodes with `set_time()`.

        Without this, every node here subscribes to /clock, only to receive what this process has sent itself. Call this before the first node exists.
        """
        cls._provides_time = True

    @classmethod
    def set_time(cls, seconds: float) -> None:
        """Set the clocks of all nodes to the simulated time. Needs `provide_time()`."""
        now = Time(nanoseconds=round(seconds * 1e9), clock_type=ClockType.ROS_TIME)
        for node in cls._nodes.values():
            node.get_clock().set_ros_time_override(now)

    @classmethod
    def spin_once(cls) -> None:
        """Calls the `spin_once()` method on the executor.
        """
        if cls._init:
            cls._spin(lambda: cls._executor.spin_once(timeout_sec=0))

    @classmethod
    def spin_waiting(cls) -> None:
        """Handles all messages and service calls that have arrived so far, and does not wait for more.
        """
        if not cls._init:
            return
        if EventsExecutor is None:
            for _ in range(3 * len(cls._nodes)):  # one call handles one message at most
                cls.spin_once()
        else:
            # Things are handled in the order in which they arrived, so this task comes after all of them
            cls._spin(lambda: cls._executor.spin_until_future_complete(cls._executor.create_task(lambda: None)))

    @classmethod
    def _spin(cls, spin) -> None:
        try:
            spin()
        except RuntimeError:
            # Ctrl+C can shut ROS down in the middle of this call. That happens in another thread, so wait a moment for it.
            time.sleep(0.2)
            if cls._context.ok():
                raise
    
    @classmethod
    def shutdown(cls) -> None:
        """Removes all ROS nodes being managed.
        """
        if cls._init:
            for node in cls._nodes.values():
                cls._executor.remove_node(node)
                node.destroy_node()
            cls._nodes.clear()
            cls._executor.shutdown(timeout_sec=None)
            rclpy.shutdown(context=cls._context)
            cls._context.destroy()
            cls._executor = None
            cls._context = None
            cls._provides_time = False
            cls._init = False