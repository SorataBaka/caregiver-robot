"""
The Raspberry Pi Mouse's buzzer, made as annoying as possible.

The raspimouse driver plays the frequency (Hz) published on the "buzzer" topic as a
std_msgs/Int16, and 0 switches it off. Check the topic exists with `ros2 topic list`
while robot/start.sh runs.

    ros2 run caregiver buzzer_test        # plays the siren for 3 seconds
"""

import math
import time

from std_msgs.msg import Int16

TOPIC = "buzzer"
# Two-tone alarm that also sweeps upward; hard to tune out
LOW, HIGH = 2000, 3500     # Hz
BEEP = 0.15                # seconds per tone
SWEEP_PERIOD = 2.0         # seconds for the whole pattern to rise and restart


def siren(t):
    """Frequency in Hz at time t (seconds since the alarm started)."""
    rise = (t % SWEEP_PERIOD) / SWEEP_PERIOD     # 0 -> 1 over each sweep
    base = LOW + (HIGH - LOW) * 0.5 * rise
    tone = base if math.floor(t / BEEP) % 2 == 0 else base + 0.5 * (HIGH - LOW)
    return int(tone)


class Buzzer:
    def __init__(self, node):
        self.pub = node.create_publisher(Int16, TOPIC, 10)
        self.started = None
        self.last = None

    def update(self, on, now=None):
        """Call often (every 50 ms or so): on=True keeps the siren going."""
        now = time.monotonic() if now is None else now
        if on and self.started is None:
            self.started = now
        elif not on:
            self.started = None
        freq = siren(now - self.started) if on else 0
        if freq != self.last:  # only publish changes
            self.pub.publish(Int16(data=freq))
            self.last = freq

    def off(self):
        self.started = None
        self.last = 0
        self.pub.publish(Int16(data=0))


def main():
    import rclpy

    rclpy.init()
    node = rclpy.create_node("buzzer_test")
    buzzer = Buzzer(node)
    end = time.monotonic() + 3
    try:
        while time.monotonic() < end:
            buzzer.update(True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):  # make sure "off" gets through
            buzzer.off()
            time.sleep(0.05)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
