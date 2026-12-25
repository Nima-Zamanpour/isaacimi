"""Publishes the simulated time on /clock from a process of its own.

Every program listens to the clock, and sending a message takes longer the more programs listen. With 60 of them, that
was a fifth of the time that the simulation needs for a step. Threads do not help, as Python waits while it publishes.
"""

import os
import signal
import struct
import subprocess
import sys

STEP = struct.Struct("d")


class ClockProcess:
    """Starts the process, and tells it the time."""

    def __init__(self) -> None:
        self._process = subprocess.Popen(
            [sys.executable, "-m", __name__], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
        )
        if not self._process.stdout.read(1):  # waits until it is ready
            raise RuntimeError("The process that publishes /clock could not be started")

    def publish(self, simulation_time: float) -> None:
        self._process.stdin.write(STEP.pack(simulation_time))

    def close(self) -> None:
        self._process.stdin.close()
        self._process.stdout.close()
        self._process.wait(timeout=5)


def main() -> None:
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from rosgraph_msgs.msg import Clock

    # Ctrl+C reaches this process too, but it has to go on until the simulation closes the pipe
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("clock")
    publisher = node.create_publisher(Clock, "/clock", 10)
    os.write(1, b"r")
    while data := os.read(0, 1024 * STEP.size):
        (now,) = STEP.unpack(data[-STEP.size :])  # if several steps have passed, only the newest time matters
        publisher.publish(Clock(clock=Time(nanoseconds=round(now * 1e9)).to_msg()))
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
