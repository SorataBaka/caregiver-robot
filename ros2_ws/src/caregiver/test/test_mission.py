"""The state machine, step by step. Run with `pixi run test`."""

from caregiver.mission import (ARRIVE_DISTANCE, CONFIRM_FALL, COOLDOWN, LOST_AFTER,
                               THUMBS_UP_TIMEOUT, Mission, Observation, State)


def reach_alarm(m):
    m.update(Observation(0.0, target=0.0))
    m.update(Observation(CONFIRM_FALL, target=0.0))
    d = m.update(Observation(CONFIRM_FALL + 1, target=0.0, front_space=ARRIVE_DISTANCE))
    assert d.state == State.ALARM
    return CONFIRM_FALL + 1


def test_searches_when_nothing_seen():
    d = Mission().update(Observation(0.0))
    assert (d.state, d.motion, d.buzzer) == (State.SEARCH, "search", False)


def test_brief_sighting_is_ignored():
    m = Mission()
    m.update(Observation(0.0, target=0.2))
    m.update(Observation(0.5, target=None))  # lost before CONFIRM_FALL
    assert m.update(Observation(CONFIRM_FALL, target=0.2)).state == State.SEARCH


def test_approaches_confirmed_fall():
    m = Mission()
    m.update(Observation(0.0, target=0.3))
    d = m.update(Observation(CONFIRM_FALL, target=0.3))
    assert (d.state, d.motion, d.target) == (State.APPROACH, "approach", 0.3)


def test_keeps_last_target_through_dropouts_then_gives_up():
    m = Mission()
    m.update(Observation(0.0, target=0.3))
    m.update(Observation(CONFIRM_FALL, target=0.3))
    d = m.update(Observation(CONFIRM_FALL + 1, target=None))
    assert (d.motion, d.target) == ("approach", 0.3)
    d = m.update(Observation(CONFIRM_FALL + LOST_AFTER + 0.1, target=None))
    assert d.state == State.SEARCH


def test_alarm_stops_and_buzzes():
    m = Mission()
    t = reach_alarm(m)
    d = m.update(Observation(t + 1))
    assert (d.motion, d.buzzer, d.watch_thumbs_up, d.notify) == ("stop", True, True, False)


def test_thumbs_up_ends_alarm_and_cools_down():
    m = Mission()
    t = reach_alarm(m)
    d = m.update(Observation(t + 2, thumbs_up=True))
    assert (d.state, d.buzzer) == (State.COOLDOWN, False)
    # A fallen person in view during the cooldown is ignored
    assert m.update(Observation(t + 3, target=0.0)).state == State.COOLDOWN
    assert m.update(Observation(t + 2 + COOLDOWN, target=0.0)).state == State.SEARCH


def test_no_thumbs_up_notifies_exactly_once_and_keeps_buzzing():
    m = Mission()
    t = reach_alarm(m)
    d = m.update(Observation(t + THUMBS_UP_TIMEOUT))
    assert (d.state, d.notify, d.buzzer) == (State.ESCALATED, True, True)
    d = m.update(Observation(t + THUMBS_UP_TIMEOUT + 5))
    assert (d.state, d.notify, d.buzzer) == (State.ESCALATED, False, True)
    d = m.update(Observation(t + THUMBS_UP_TIMEOUT + 6, thumbs_up=True))
    assert d.state == State.COOLDOWN
