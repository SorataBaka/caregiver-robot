"""
Turns the mission's motion ("search" / "approach" / "stop") into speeds.
No ROS in here; caregiver_node.py passes the result through the lidar guard, which always
has the last word, before sending it to the robot.

Speeds are (forward m/s, turn rad/s). ROS counts left turns as positive.
"""

import math

# Approach
APPROACH_SPEED = 0.10       # m/s when far away and facing the person
APPROACH_SLOW_FROM = 0.60   # metres of free space ahead where it starts slowing down
MAX_TURN = 1.2              # rad/s with the person at the edge of the picture
CENTER_WITHIN = 0.10        # offsets smaller than this count as centred
DRIVE_WITHIN = 0.40         # only drive forward while the person is this close to centre

# Search
SPIN_SPEED = 0.6            # rad/s; slow, so the camera gets a sharp look all around
CRUISE_SPEED = 0.08         # m/s
CRUISE_TIME = 4.0           # seconds of driving between spins
BLOCKED_SPACE = 0.35        # metres ahead below which it stops cruising and spins again


def limit(value, low, high):
    return max(low, min(high, value))


def approach(target, front_space):
    """
    Head for a person at horizontal position target (-1 left .. 1 right of the picture).
    Turn towards them, and drive only while they're roughly in front.
    """
    amount = limit((abs(target) - CENTER_WITHIN) / (1 - CENTER_WITHIN), 0.0, 1.0)
    turn = MAX_TURN * amount
    turn = -turn if target > 0 else turn  # person on the right -> turn right (negative)

    forward = 0.0
    if abs(target) < DRIVE_WITHIN:
        # Slow down as the free space ahead runs out; the mission stops at ARRIVE_DISTANCE
        forward = APPROACH_SPEED * limit(front_space / APPROACH_SLOW_FROM, 0.3, 1.0)
    return forward, turn


class SearchPattern:
    """
    Spin once on the spot to look around, then drive straight for a while, and repeat.
    When something is ahead, it spins again, which also turns it to face a new direction.

    TODO: smarter search (wall following, covering the room, remembering where it's been).
    """

    def __init__(self):
        self.phase = "spin"
        self.phase_start = None

    def restart(self):
        self.phase, self.phase_start = "spin", None

    def update(self, now, front_space):
        if self.phase_start is None:
            self.phase_start = now
        elapsed = now - self.phase_start

        if self.phase == "spin":
            if elapsed >= 2 * math.pi / SPIN_SPEED and front_space > BLOCKED_SPACE:
                self.phase, self.phase_start = "cruise", now
            return 0.0, SPIN_SPEED

        if elapsed >= CRUISE_TIME or front_space <= BLOCKED_SPACE:
            self.phase, self.phase_start = "spin", now
            return 0.0, SPIN_SPEED
        return CRUISE_SPEED, 0.0
