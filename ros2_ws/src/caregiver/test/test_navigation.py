"""Speeds from navigation.py and the target centre from fall_detector.py."""

import math

import numpy as np

from caregiver.fall_detector import Person, center, horizontal_offset, pick_target
from caregiver.navigation import BLOCKED_SPACE, SPIN_SPEED, SearchPattern, approach


def test_approach_turns_towards_person():
    assert approach(0.8, math.inf)[1] < 0   # on the right -> turn right (negative)
    assert approach(-0.8, math.inf)[1] > 0
    assert approach(0.0, math.inf) == (approach(0.0, math.inf)[0], 0.0)


def test_approach_drives_only_when_roughly_in_front():
    assert approach(0.0, math.inf)[0] > 0
    assert approach(0.9, math.inf)[0] == 0


def test_search_spins_then_cruises_and_spins_when_blocked():
    s = SearchPattern()
    assert s.update(0.0, math.inf) == (0.0, SPIN_SPEED)
    forward, turn = s.update(2 * math.pi / SPIN_SPEED + 0.1, math.inf)
    assert forward == 0.0  # the step that finishes the spin
    forward, turn = s.update(2 * math.pi / SPIN_SPEED + 0.2, math.inf)
    assert forward > 0 and turn == 0
    assert s.update(2 * math.pi / SPIN_SPEED + 0.3, BLOCKED_SPACE)[0] == 0


def person(xs, conf, fallen=True, score=0.9, track_id=None):
    kp = np.zeros((17, 2))
    kp[:len(xs), 0] = xs
    c = np.zeros(17)
    c[:len(conf)] = conf
    return Person((0, 0, 100, 100), kp, c, score, fallen, track_id)


def test_center_ignores_hidden_keypoints():
    p = person([100, 200, 300, 999], [0.9, 0.9, 0.9, 0.1])
    assert center(p)[0] == 200
    assert horizontal_offset(p, 400) == 0.0


def test_center_falls_back_to_box():
    assert center(person([300], [0.9])) == (50, 50)


def test_pick_target_prefers_followed_person():
    a = person([0], [1], score=0.6, track_id=1)
    b = person([0], [1], score=0.9, track_id=2)
    standing = person([0], [1], fallen=False, score=0.99)
    assert pick_target([a, b, standing]) is b
    assert pick_target([a, b, standing], previous_id=1) is a
    assert pick_target([standing]) is None
