"""
The robot's decision-making, as a state machine. No ROS, camera or models in here: it
only gets an Observation each step and returns a Decision, so it can be tested on its own
(see test/test_mission.py).

    SEARCH ──fallen person seen for CONFIRM_FALL s──▶ APPROACH
    APPROACH ──close enough (lidar)──▶ ALARM          (target lost for LOST_AFTER s ▶ SEARCH)
    ALARM ──thumbs up──▶ COOLDOWN                     (no thumbs up for THUMBS_UP_TIMEOUT s ▶ ESCALATED)
    ESCALATED ──thumbs up──▶ COOLDOWN                 (help was notified once; keeps buzzing)
    COOLDOWN ──COOLDOWN s──▶ SEARCH                   (searches, but ignores fallen people)
"""

import math
from dataclasses import dataclass
from enum import Enum

CONFIRM_FALL = 1.0         # seconds a fallen person must be seen before going to them
LOST_AFTER = 3.0           # seconds without seeing them before giving up the approach
ARRIVE_DISTANCE = 0.30     # metres of free space ahead (lidar) that counts as "arrived"
THUMBS_UP_TIMEOUT = 10.0   # seconds to wait for a thumbs up before notifying
COOLDOWN = 30.0            # seconds to ignore fallen people after a thumbs up, so the
                           # same person doesn't set it off again straight away


class State(Enum):
    SEARCH = "search"
    APPROACH = "approach"
    ALARM = "alarm"
    ESCALATED = "escalated"
    COOLDOWN = "cooldown"


@dataclass
class Observation:
    """What the robot knows this step."""
    now: float                      # seconds, monotonic
    target: float | None = None     # horizontal position of the fallen person in the picture,
                                    # -1 (left edge) .. 1 (right edge), or None if none seen
    thumbs_up: bool = False         # a verified thumbs up (already filtered over frames)
    front_space: float = math.inf   # free space straight ahead in metres, from the lidar


@dataclass
class Decision:
    """What the robot should do this step."""
    state: State
    motion: str                     # "search", "approach" or "stop"
    target: float | None = None     # where to steer, when motion is "approach"
    buzzer: bool = False
    watch_thumbs_up: bool = False   # run the thumbs-up model (instead of the fall model)
    notify: bool = False            # True for exactly one step: send the alert now


class Mission:
    def __init__(self):
        self.state = State.SEARCH
        self.since = 0.0             # when the current state started
        self.fall_seen_since = None  # SEARCH: when we started seeing a fallen person
        self.last_target = None
        self.last_target_time = 0.0

    def enter(self, state, now):
        self.state, self.since = state, now
        self.fall_seen_since = None

    def update(self, obs: Observation) -> Decision:
        now = obs.now
        if obs.target is not None:
            self.last_target, self.last_target_time = obs.target, now

        if self.state == State.SEARCH:
            if obs.target is None:
                self.fall_seen_since = None
            elif self.fall_seen_since is None:
                self.fall_seen_since = now
            elif now - self.fall_seen_since >= CONFIRM_FALL:
                self.enter(State.APPROACH, now)
                return self.update(obs)
            return Decision(self.state, "search")

        if self.state == State.APPROACH:
            if obs.front_space <= ARRIVE_DISTANCE:
                self.enter(State.ALARM, now)
                return self.update(obs)
            if now - self.last_target_time > LOST_AFTER:
                self.enter(State.SEARCH, now)
                return Decision(self.state, "search")
            # Keep heading where they were last seen through brief detection dropouts
            return Decision(self.state, "approach", target=self.last_target)

        if self.state in (State.ALARM, State.ESCALATED):
            if obs.thumbs_up:
                self.enter(State.COOLDOWN, now)
                return Decision(self.state, "search")
            notify = False
            if self.state == State.ALARM and now - self.since >= THUMBS_UP_TIMEOUT:
                self.enter(State.ESCALATED, now)
                notify = True
            return Decision(self.state, "stop", buzzer=True, watch_thumbs_up=True,
                            notify=notify)

        if self.state == State.COOLDOWN:
            if now - self.since >= COOLDOWN:
                self.enter(State.SEARCH, now)
            return Decision(self.state, "search")

        raise AssertionError(f"unknown state {self.state}")

    def reset(self, now):
        """Go back to searching, e.g. when the operator presses a key."""
        self.enter(State.SEARCH, now)
