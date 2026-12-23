from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from isaacimi.robot_plugin import ImiRobotPlugin

if TYPE_CHECKING:
    from isaacimi.imi_robot import ImiRobot


class BatteryPlugin(ImiRobotPlugin):
    """Tracks and publishes a simple battery state for a robot.

    Behavior:
    - Maintains `robot.state["battery_soc"]` in [0.0, 1.0]
    - Linearly drains SoC each physics step by `drain_per_second * dt`
    - Publishes minimal battery info: temperature, motor voltages, battery%
    """

    def __init__(self, robot_name: str) -> None:
        super().__init__(robot_name)
        self._drain_per_second: float = 0.0
        self._initial_soc: float = 1.0
        self._publish_ros: bool = True
        self._topic: str = "battery_state"
        self._frame_id: str = "base_link"
        self._voltage_nominal: float = 46.0  # Nominal/resting voltage
        self._voltage_charging: float = 49.5  # Voltage when plugged in/charging
        self._current_voltage: float = 46.0  # Dynamic voltage (drops under load)
        self._voltage_drop_moving: float = 2.0  # Stabilized voltage drop when motors are active
        self._voltage_drop_initial: float = 4.0  # Initial voltage drop when starting movement
        self._voltage_drop_transition_rate: float = 1.0  # V/s rate from 4V to 2V drop
        self._voltage_recovery_rate: float = 5.0  # V/s recovery rate when idle
        self._capacity_ah: float = 10.0
        self._publish_period: float = 3.0
        self._publish_accum: float = 0.0
        self._current_voltage_drop: float = 0.0  # Tracks actual voltage drop (0-4V)

        self._ros_pub_info = None
        self._String = None
        self._temperature: float = 25.0  # Simulated temperature in Celsius
        self._ros_import_err_logged = False

        # Motion-aware drain settings
        self._motion_multiplier: float = 8.0  # Moving is ~8x more power consuming
        self._motion_speed_threshold: float = 0.01  # m/s
        self._prev_pos: Optional[tuple[float, float, float]] = None

    def on_plugin_load(
        self,
        drain_per_second: float = 0.0005,
        initial_soc: float = 1.0,
        publish_ros: bool = True,
        topic: str = "battery_state",
        frame_id: str = "base_link",
        voltage_nominal: float = 46.0,
        voltage_charging: float = 49.5,
        voltage_drop_moving: float = 2.0,
        voltage_drop_initial: float = 4.0,
        voltage_drop_transition_rate: float = 1.0,
        voltage_recovery_rate: float = 5.0,
        capacity_ah: float = 10.0,
        publish_period_sec: float = 3.0,
        # New (optional): increase drain when robot is moving
        motion_multiplier: float = 8.0,
        motion_speed_threshold: float = 0.01,
    ) -> None:
        self._drain_per_second = max(drain_per_second, 0.0)
        self._initial_soc = max(0.0, min(1.0, initial_soc))
        self._publish_ros = publish_ros
        self._topic = topic
        self._frame_id = frame_id
        self._voltage_nominal = max(voltage_nominal, 0.0)
        self._voltage_charging = max(voltage_charging, 0.0)
        self._current_voltage = self._voltage_nominal
        self._voltage_drop_moving = max(voltage_drop_moving, 0.0)
        self._voltage_drop_initial = max(voltage_drop_initial, 0.0)
        self._voltage_drop_transition_rate = max(voltage_drop_transition_rate, 0.0)
        self._voltage_recovery_rate = max(voltage_recovery_rate, 0.0)
        self._capacity_ah = capacity_ah
        self._publish_period = max(publish_period_sec, 0.0)
        self._publish_accum = 0.0
        self._current_voltage_drop = 0.0

        # Motion-aware drain
        self._motion_multiplier = max(motion_multiplier, 1.0)
        self._motion_speed_threshold = max(motion_speed_threshold, 0.0)

        if self._publish_ros:
            try:
                from std_msgs.msg import String  # type: ignore

                self._String = String
                self._ros_pub_info = self.ros_node.create_publisher(String, f"{self._topic}_info", 10)
            except Exception:
                # Defer erroring until publish attempt; avoid breaking non-ROS runs
                self._String = None
                self._ros_pub_info = None
                self._ros_import_err_logged = False

    def initialize(self, robot: ImiRobot) -> None:
        # Initialize the battery state on the robot
        robot.state.setdefault("battery_soc", self._initial_soc)
        robot.state.setdefault("battery_voltage", self._voltage_nominal)
        robot.state.setdefault("battery_temperature", 25.0)
        self._current_voltage = self._voltage_nominal
        self._temperature = 25.0
        self._publish_accum = 0.0
        try:
            pos, _ = robot.get_world_pose()
            self._prev_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
        except Exception:
            self._prev_pos = None

    def on_physics_step(self, robot: ImiRobot, step_size: float) -> None:
        # Update SoC and voltage
        soc = float(robot.state.get("battery_soc", self._initial_soc))
        dt = max(step_size, 0.0)
        is_moving = False
        
        if soc > 0.0 and self._drain_per_second > 0.0:
            factor = 1.0

            # Estimate linear speed from pose delta (world frame)
            if dt > 0.0:
                try:
                    pos, _ = robot.get_world_pose()
                    curr_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
                    if self._prev_pos is not None:
                        dx = curr_pos[0] - self._prev_pos[0]
                        dy = curr_pos[1] - self._prev_pos[1]
                        dz = curr_pos[2] - self._prev_pos[2]
                        lin_speed = (dx*dx + dy*dy + dz*dz) ** 0.5 / dt
                        if lin_speed > self._motion_speed_threshold:
                            factor = self._motion_multiplier
                            is_moving = True
                    self._prev_pos = curr_pos
                except Exception:
                    # If pose query fails, keep default factor
                    pass

            soc = max(0.0, soc - (self._drain_per_second * factor) * dt)
            robot.state["battery_soc"] = soc
        
        # Simulate temperature (increases when moving, decreases when idle)
        if is_moving:
            self._temperature = min(45.0, self._temperature + 2.0 * dt)  # Heat up to max 45°C
        else:
            self._temperature = max(25.0, self._temperature - 1.0 * dt)  # Cool down to 25°C
        robot.state["battery_temperature"] = self._temperature
        
        # Update voltage based on motion (simulates motor load)
        if is_moving:
            # Voltage drop transitions from initial (4V) to stabilized (2V)
            # When starting to move, voltage drop increases quickly to initial drop
            if self._current_voltage_drop < self._voltage_drop_initial:
                # Quick ramp up to initial drop (10x faster than transition down)
                self._current_voltage_drop = min(
                    self._voltage_drop_initial,
                    self._current_voltage_drop + self._voltage_drop_transition_rate * 10.0 * dt
                )
            # Then gradually stabilizes to lower drop over time
            elif self._current_voltage_drop > self._voltage_drop_moving:
                self._current_voltage_drop = max(
                    self._voltage_drop_moving,
                    self._current_voltage_drop - self._voltage_drop_transition_rate * dt
                )
            
            target_voltage = self._voltage_nominal - self._current_voltage_drop
            self._current_voltage = target_voltage
        else:
            # When idle, voltage drop decreases back to zero
            if self._current_voltage_drop > 0.0 and dt > 0.0:
                self._current_voltage_drop = max(0.0, self._current_voltage_drop - self._voltage_drop_transition_rate * dt)
            
            # Voltage recovers gradually when idle
            if self._current_voltage < self._voltage_nominal and dt > 0.0:
                recovery = self._voltage_recovery_rate * dt
                self._current_voltage = min(self._voltage_nominal, self._current_voltage + recovery)
        
        # Also factor in battery depletion - voltage drops as battery depletes
        voltage_from_soc = self._voltage_nominal * max(0.7, soc)  # Min 70% voltage at 0% SOC
        self._current_voltage = min(self._current_voltage, voltage_from_soc)
        robot.state["battery_voltage"] = self._current_voltage

        # Optionally publish ROS battery state
        if self._publish_ros:
            self._publish_accum += max(step_size, 0.0)
            while self._publish_accum >= self._publish_period:
                self._publish_battery(robot, soc)
                self._publish_accum -= self._publish_period

    def _publish_battery(self, robot: ImiRobot, soc: float) -> None:
        if self._ros_pub_info is None or self._String is None:
            if not self._ros_import_err_logged:
                # Try one more time to set up the publisher (late import)
                try:
                    from std_msgs.msg import String  # type: ignore

                    self._String = String
                    self._ros_pub_info = self.ros_node.create_publisher(String, f"{self._topic}_info", 10)
                except Exception:
                    # Log only once to avoid spamming
                    try:
                        self.ros_node.get_logger().warn(
                            f"BatteryPlugin: std_msgs not available; skipping ROS publishing for {self._robot_name}."
                        )
                    except Exception:
                        pass
                    self._ros_import_err_logged = True
                    return

        try:
            # Publish minimal battery info: temp, voltages, battery%
            msg = self._String()
            motor_v = self._current_voltage
            msg.data = (
                f"Temp: {self._temperature:.1f}C | "
                f"M1: {motor_v:.2f}V | M2: {motor_v:.2f}V | M3: {motor_v:.2f}V | M4: {motor_v:.2f}V | "
                f"Battery: {soc*100:.1f}%"
            )
            self._ros_pub_info.publish(msg)
        except Exception as e:
            try:
                self.ros_node.get_logger().error(f"BatteryPlugin publish error: {e}")
            except Exception:
                pass
